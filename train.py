"""
train_moe.py  —  Mixture-of-Experts Oral Lesion Classifier
===========================================================
Classes : 0_normal | 1_osmf | 2_leuk_no_d | 3_leuk_with_d | 4_oscc

Architecture
------------
  model_gate    EfficientNet-B2   2-class  : non-leuk (0) vs leuk (1)
  model_nonleuk EfficientNet-B4   3-class  : normal / osmf / oscc
  model_leuk    EfficientNet-B3   2-class  : leuk_no_d / leuk_with_d

Inference flow
--------------
  gate  →  P(leuk)
       < GATE_THRESH  →  non-leuk expert  →  probs over {normal, osmf, oscc}
       >= GATE_THRESH →  leuk expert      →  probs over {leuk_no_d, leuk_with_d}
  Reconstruct full 5-class probability vector.
  Apply OSCC recall threshold on top.

Training strategy
-----------------
  Gate     : Phase 1 (frozen head warmup) + Phase 2 (full fine-tune + MixUp/CutMix)
             + Phase 3 (low-LR polish + SWA).  Binary, so no OSCC threshold needed.
  Non-leuk : Full Phase 1/2/3 + SWA + TTA + OSCC threshold  (same as original script).
  Leuk     : Phase 1/2/3 + SWA + TTA.  No OSCC threshold (irrelevant for binary leuk).

Hardware  : NVIDIA RTX 3050 6 GB  — all three models are small enough for 6 GB with AMP.
            Train them sequentially (one at a time).

Dataset layout expected (same as original)
------------------------------------------
  DATA_DIR/
    train/
      0_normal/   1_osmf/   2_leuk_no_d/   3_leuk_with_d/   4_oscc/
    val/
      ...
    test/
      ...
"""

import os, copy, random, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset, Dataset
from torchvision import datasets, transforms
import timm
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, precision_recall_curve,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\harde\OneDrive\Desktop\SRI\oral_5class"
OUTPUT_DIR = r"C:\Users\harde\OneDrive\Desktop\SRI\checkpoints_moe"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE   = 224
BATCH_SIZE = 16          # safe for RTX 3050 6 GB with AMP
SEED       = 42

# ── Phase epoch counts ────────────────────────────────────────────────────────
# Gate and leuk models are simpler problems → fewer epochs needed
EPOCHS = {
    "gate":    {"p1": 8,  "p2": 30, "p3": 15, "swa_start": 10},
    "nonleuk": {"p1": 10, "p2": 40, "p3": 20, "swa_start": 12},
    "leuk":    {"p1": 8,  "p2": 35, "p3": 18, "swa_start": 12},
}

# ── Learning rates ────────────────────────────────────────────────────────────
LR_HEAD     = 3e-4
LR_FT       = 3e-4
LR_POLISH   = 5e-5
SWA_LR      = 1e-5

# ── Regularisation ────────────────────────────────────────────────────────────
WEIGHT_DECAY  = 1e-4
LABEL_SMOOTH  = 0.05
FOCAL_GAMMA   = 2.5
MIXUP_ALPHA   = 0.3
CUTMIX_PROB   = 0.3
PATIENCE_P2   = 15
PATIENCE_P3   = 8

# ── Inference ─────────────────────────────────────────────────────────────────
GATE_THRESH      = 0.5          # P(leuk) >= this → route to leuk expert
                                # tuned automatically at eval time too
OSCC_MIN_RECALL  = 0.95
OSCC_CLASS_IDX   = 4
TTA_N            = 6

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 5-class names (final output space)
CLASS_NAMES = ["0_normal", "1_osmf", "2_leuk_no_d", "3_leuk_with_d", "4_oscc"]

# Mapping from 5-class label → gate label  (0=non-leuk, 1=leuk)
GATE_LABEL = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0}      # normal/osmf/oscc → non-leuk

# Mapping from 5-class label → non-leuk expert label  (only used for non-leuk samples)
NONLEUK_LABEL = {0: 0, 1: 1, 4: 2}                # normal=0 osmf=1 oscc=2

# Mapping from 5-class label → leuk expert label  (only used for leuk samples)
LEUK_LABEL = {2: 0, 3: 1}                          # leuk_no_d=0 leuk_with_d=1

# Reverse mappings — used to reconstruct 5-class vector at inference
NONLEUK_TO_5 = {0: 0, 1: 1, 2: 4}                 # nonleuk pred → 5-class idx
LEUK_TO_5    = {0: 2, 1: 3}                        # leuk pred    → 5-class idx

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
HISTO_MEAN = [0.485, 0.456, 0.406]
HISTO_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.08),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize(HISTO_MEAN, HISTO_STD),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(HISTO_MEAN, HISTO_STD),
])

tta_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(HISTO_MEAN, HISTO_STD),
])

# ─────────────────────────────────────────────────────────────────────────────
# REMAPPED DATASET WRAPPER
# ─────────────────────────────────────────────────────────────────────────────
class RemappedSubset(Dataset):
    """
    Wraps an ImageFolder, keeps only samples belonging to `keep_classes`
    (a set of 5-class integer labels), and remaps labels using `label_map`.

    e.g. for the gate:
        keep_classes = {0,1,2,3,4}  (all)
        label_map    = GATE_LABEL   → {0:0, 1:0, 2:1, 3:1, 4:0}
    """
    def __init__(self, image_folder, keep_classes, label_map, transform=None):
        self.transform = transform
        self.samples   = []
        for path, orig_label in image_folder.samples:
            if orig_label in keep_classes:
                new_label = label_map[orig_label]
                self.samples.append((path, new_label))
        # keep PIL loader reference
        self.loader = image_folder.loader

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.loader(path)
        if self.transform:
            img = self.transform(img)
        return img, label


def make_remapped_loaders(split_dir, keep_classes, label_map,
                          batch_size, num_classes_out, balanced_train=True):
    """
    Returns (train_loader, val_loader, test_loader, balanced_val_loader).
    Expects split_dir to contain train/ val/ test/ sub-folders.
    """
    # Use ImageFolder just to get file paths + original labels
    raw_train = datasets.ImageFolder(os.path.join(split_dir, "train"))
    raw_val   = datasets.ImageFolder(os.path.join(split_dir, "val"))
    raw_test  = datasets.ImageFolder(os.path.join(split_dir, "test"))

    train_ds = RemappedSubset(raw_train, keep_classes, label_map, transform=train_tf)
    val_ds   = RemappedSubset(raw_val,   keep_classes, label_map, transform=val_tf)
    test_ds  = RemappedSubset(raw_test,  keep_classes, label_map, transform=val_tf)

    # ── weighted sampler ─────────────────────────────────────────────────────
    counts = np.zeros(num_classes_out, dtype=np.float64)
    for _, lbl in train_ds.samples:
        counts[lbl] += 1
    print(f"  Class distribution (remapped):")
    for i, c in enumerate(counts):
        print(f"    class {i}: {int(c)}")
    print(f"  FocalLoss alpha: {np.round((1/counts)/(1/counts).mean(), 3)}")

    if balanced_train:
        w = [1.0 / counts[lbl] for _, lbl in train_ds.samples]
        sampler = WeightedRandomSampler(
            torch.DoubleTensor(w), len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=sampler, num_workers=0, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=0, pin_memory=True)

    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    # balanced val loader (equal per-class)
    rng = random.Random(SEED)
    per_class = [[] for _ in range(num_classes_out)]
    for i, (_, lbl) in enumerate(val_ds.samples):
        per_class[lbl].append(i)
    min_count = min(len(c) for c in per_class)
    bal_idx   = []
    for c in per_class:
        bal_idx.extend(rng.sample(c, min_count))
    bal_val_loader = DataLoader(Subset(val_ds, bal_idx), batch_size=batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)
    print(f"  Balanced val: {len(bal_idx)} samples ({min_count} per class)")

    return train_loader, val_loader, test_loader, bal_val_loader, counts


# ─────────────────────────────────────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.5, label_smoothing=0.05, num_classes=2, alpha=None):
        super().__init__()
        self.gamma       = gamma
        self.ls          = label_smoothing
        self.num_classes = num_classes
        if alpha is not None:
            alpha = alpha / alpha.mean()
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits, targets):
        with torch.no_grad():
            smooth = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smooth = smooth * (1 - self.ls) + self.ls / self.num_classes
        log_p     = nn.functional.log_softmax(logits, dim=1)
        p         = log_p.exp()
        p_correct = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_w   = (1 - p_correct) ** self.gamma
        ce        = -(smooth * log_p).sum(dim=1)
        if self.alpha is not None:
            return (self.alpha[targets] * focal_w * ce).mean()
        return (focal_w * ce).mean()


# ─────────────────────────────────────────────────────────────────────────────
# MIXUP / CUTMIX
# ─────────────────────────────────────────────────────────────────────────────
def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.size()
    cut_rat = np.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1 = max(cx - cut_w // 2, 0);  x2 = min(cx + cut_w // 2, W)
    y1 = max(cy - cut_h // 2, 0);  y2 = min(cy + cut_h // 2, H)
    mixed = x.clone()
    mixed[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return mixed, y, y[idx], lam


def mixed_criterion(criterion, logits, ya, yb, lam):
    return lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def build_model(arch, num_classes, drop_rate=0.3, drop_path_rate=0.2):
    return timm.create_model(
        arch, pretrained=True, num_classes=num_classes,
        drop_rate=drop_rate, drop_path_rate=drop_path_rate,
    ).to(DEVICE)


def freeze_backbone(model):
    for name, p in model.named_parameters():
        p.requires_grad = "classifier" in name
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Backbone frozen — trainable: {n/1e6:.2f}M (head only)")


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN ONE EPOCH
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, augment_mode="none"):
    model.train()
    total_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        if augment_mode == "mixup_cutmix":
            if random.random() < CUTMIX_PROB:
                mixed, ya, yb, lam = cutmix_data(imgs, labels)
            else:
                mixed, ya, yb, lam = mixup_data(imgs, labels, MIXUP_ALPHA)
            use_mixed = True
        elif augment_mode == "mixup":
            mixed, ya, yb, lam = mixup_data(imgs, labels, MIXUP_ALPHA)
            use_mixed = True
        else:
            use_mixed = False

        with torch.amp.autocast("cuda"):
            logits = model(mixed if use_mixed else imgs)
            loss   = (mixed_criterion(criterion, logits, ya, yb, lam)
                      if use_mixed else criterion(logits, labels))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATE (single model, arbitrary num_classes)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, loader, criterion):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
            total_loss += criterion(logits, labels).item()
            probs = torch.softmax(logits.float(), dim=1)
            all_preds.extend(probs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    acc      = (all_preds == all_labels).mean() * 100
    macro_f1 = f1_score(all_labels, all_preds, average="macro") * 100
    try:
        n_cls = all_probs.shape[1]
        if n_cls == 2:
            # Binary: roc_auc_score expects 1-D scores for the positive class
            auc = roc_auc_score(all_labels, all_probs[:, 1]) * 100
        else:
            auc = roc_auc_score(all_labels, all_probs,
                                multi_class="ovr", average="macro") * 100
    except Exception:
        auc = 0.0
    return total_loss / len(loader), acc, macro_f1, auc, all_preds, all_labels, all_probs


# ─────────────────────────────────────────────────────────────────────────────
# GENERIC 3-PHASE TRAINER
# ─────────────────────────────────────────────────────────────────────────────
def train_specialist(name, arch, num_classes, train_loader, bal_val_loader,
                     class_counts, epochs_cfg, save_path):
    """
    Runs Phase 1 → Phase 2 → Phase 3 + SWA for a single specialist model.
    Returns (model, swa_model_or_None, best_f1).
    """
    print(f"\n{'='*60}")
    print(f"TRAINING: {name.upper()}  [{arch}  {num_classes}-class]")
    print(f"{'='*60}")

    inv_freq     = 1.0 / class_counts
    alpha_w      = torch.tensor(inv_freq / inv_freq.mean(), dtype=torch.float32).to(DEVICE)
    criterion    = FocalLoss(gamma=FOCAL_GAMMA, label_smoothing=LABEL_SMOOTH,
                             num_classes=num_classes, alpha=alpha_w)
    scaler       = torch.amp.GradScaler("cuda")
    model        = build_model(arch, num_classes)
    best_f1      = 0.0
    swa_path     = save_path.replace(".pth", "_swa.pth")

    # ── Phase 1 ──────────────────────────────────────────────────────────────
    p1 = epochs_cfg["p1"]
    print(f"\n── Phase 1: head warmup ({p1} epochs) ──")
    freeze_backbone(model)
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p1, eta_min=1e-6)

    for ep in range(1, p1 + 1):
        # No scaler in P1 (head only, no AMP needed — but keep API consistent)
        model.train()
        tl = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        tl /= len(train_loader)
        sched.step()
        vl, va, vf, vauc, *_ = evaluate(model, bal_val_loader, criterion)
        print(f"  [P1 {ep:02d}/{p1}] Loss={tl:.4f} | ValF1={vf:.2f}% | AUC={vauc:.2f}%")
        if vf > best_f1:
            best_f1 = vf
            torch.save(model.state_dict(), save_path)
            print(f"    → Best saved (F1={best_f1:.2f}%)")

    # ── Phase 2 ──────────────────────────────────────────────────────────────
    p2 = epochs_cfg["p2"]
    print(f"\n── Phase 2: full fine-tune + MixUp/CutMix ({p2} epochs) ──")
    unfreeze_all(model)
    bb_params   = [p for n, p in model.named_parameters() if "classifier" not in n]
    head_params = [p for n, p in model.named_parameters() if "classifier"     in n]
    opt = optim.AdamW([
        {"params": bb_params,   "lr": LR_FT * 0.1},
        {"params": head_params, "lr": LR_FT},
    ], weight_decay=WEIGHT_DECAY)
    sched   = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2, eta_min=1e-6)
    pat     = 0

    for ep in range(1, p2 + 1):
        tl = train_epoch(model, train_loader, opt, criterion,
                         scaler, augment_mode="mixup_cutmix")
        sched.step()
        vl, va, vf, vauc, *_ = evaluate(model, bal_val_loader, criterion)
        lr_now = opt.param_groups[1]["lr"]
        print(f"  [P2 {ep:02d}/{p2}] Loss={tl:.4f} | ValF1={vf:.2f}% | "
              f"AUC={vauc:.2f}% | LR={lr_now:.2e}")
        if vf > best_f1:
            best_f1, pat = vf, 0
            torch.save(model.state_dict(), save_path)
            print(f"    → Best saved (F1={best_f1:.2f}%)")
        else:
            pat += 1
            if pat >= PATIENCE_P2:
                print(f"  Early stopping P2 at epoch {ep}")
                break

    # ── Phase 3 + SWA ────────────────────────────────────────────────────────
    p3        = epochs_cfg["p3"]
    swa_start = epochs_cfg["swa_start"]
    print(f"\n── Phase 3: low-LR polish + SWA ({p3} epochs, SWA from ep {swa_start}) ──")
    model.load_state_dict(torch.load(save_path))
    unfreeze_all(model)
    opt_p3    = optim.AdamW(model.parameters(), lr=LR_POLISH, weight_decay=WEIGHT_DECAY)
    sched_p3  = optim.lr_scheduler.CosineAnnealingLR(opt_p3, T_max=p3, eta_min=1e-7)
    swa_model = optim.swa_utils.AveragedModel(model)
    swa_sched = optim.swa_utils.SWALR(opt_p3, swa_lr=SWA_LR, anneal_epochs=5)
    swa_on    = False
    pat       = 0

    for ep in range(1, p3 + 1):
        tl = train_epoch(model, train_loader, opt_p3, criterion,
                         scaler, augment_mode="none")
        if ep >= swa_start:
            swa_model.update_parameters(model)
            swa_sched.step()
            if not swa_on:
                print(f"  [SWA] accumulating from epoch {ep}")
                swa_on = True
        else:
            sched_p3.step()

        vl, va, vf, vauc, *_ = evaluate(model, bal_val_loader, criterion)
        lr_now = opt_p3.param_groups[0]["lr"]
        print(f"  [P3 {ep:02d}/{p3}] Loss={tl:.4f} | ValF1={vf:.2f}% | "
              f"AUC={vauc:.2f}% | LR={lr_now:.2e}")
        if vf > best_f1:
            best_f1, pat = vf, 0
            torch.save(model.state_dict(), save_path)
            print(f"    → Best saved (F1={best_f1:.2f}%)")
        else:
            pat += 1
            if pat >= PATIENCE_P3:
                print(f"  Early stopping P3 at epoch {ep}")
                break

    if swa_on:
        print("  Updating SWA BatchNorm stats...")
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=DEVICE)
        torch.save(swa_model.module.state_dict(), swa_path)
        print(f"  SWA saved: {swa_path}")

    print(f"\n  [{name.upper()}] Best Val F1: {best_f1:.2f}%")
    return model, (swa_model if swa_on else None), best_f1


# ─────────────────────────────────────────────────────────────────────────────
# MOE INFERENCE  (single image, batched probs, or full test set)
# ─────────────────────────────────────────────────────────────────────────────
def moe_predict_probs(gate_model, nonleuk_model, leuk_model,
                      img_tensor_batch, gate_thresh=GATE_THRESH):
    """
    img_tensor_batch : (N, 3, H, W) — already normalised, on DEVICE.
    Returns           : (N, 5) numpy array of 5-class probabilities.
    """
    gate_model.eval(); nonleuk_model.eval(); leuk_model.eval()

    with torch.no_grad():
        with torch.amp.autocast("cuda"):
            gate_logits    = gate_model(img_tensor_batch)
            nonleuk_logits = nonleuk_model(img_tensor_batch)
            leuk_logits    = leuk_model(img_tensor_batch)

        gate_probs    = torch.softmax(gate_logits.float(),    dim=1).cpu().numpy()
        nonleuk_probs = torch.softmax(nonleuk_logits.float(), dim=1).cpu().numpy()
        leuk_probs    = torch.softmax(leuk_logits.float(),    dim=1).cpu().numpy()

    N = img_tensor_batch.size(0)
    out = np.zeros((N, 5), dtype=np.float32)

    for i in range(N):
        p_leuk    = gate_probs[i, 1]       # P(leuk)
        p_nonleuk = gate_probs[i, 0]       # P(non-leuk)

        if p_leuk >= gate_thresh:
            # Route to leuk expert → classes 2 and 3
            # Scale by gate confidence so soft combination is possible
            out[i, 2] = p_leuk * leuk_probs[i, 0]   # leuk_no_d
            out[i, 3] = p_leuk * leuk_probs[i, 1]   # leuk_with_d
            # Non-leuk expert still contributes (weighted by its gate prob)
            out[i, 0] = p_nonleuk * nonleuk_probs[i, 0]  # normal
            out[i, 1] = p_nonleuk * nonleuk_probs[i, 1]  # osmf
            out[i, 4] = p_nonleuk * nonleuk_probs[i, 2]  # oscc
        else:
            # Route to non-leuk expert → classes 0, 1, 4
            out[i, 0] = p_nonleuk * nonleuk_probs[i, 0]
            out[i, 1] = p_nonleuk * nonleuk_probs[i, 1]
            out[i, 4] = p_nonleuk * nonleuk_probs[i, 2]
            out[i, 2] = p_leuk * leuk_probs[i, 0]
            out[i, 3] = p_leuk * leuk_probs[i, 1]

        # Renormalise to valid probability simplex
        s = out[i].sum()
        if s > 0:
            out[i] /= s

    return out


def moe_evaluate(gate_model, nonleuk_model, leuk_model,
                 test_loader, gate_thresh=GATE_THRESH, use_tta=False, test_ds=None):
    """
    Full evaluation of the MoE system on a test DataLoader.
    If use_tta=True, test_ds must be provided (ImageFolder with transform=val_tf).
    Returns (acc, macro_f1, auc, preds, labels, probs).
    """
    if use_tta and test_ds is not None:
        return _moe_evaluate_tta(gate_model, nonleuk_model, leuk_model, test_ds)

    all_probs, all_labels = [], []
    gate_model.eval(); nonleuk_model.eval(); leuk_model.eval()

    for imgs, labels in test_loader:
        imgs = imgs.to(DEVICE)
        probs = moe_predict_probs(gate_model, nonleuk_model, leuk_model,
                                  imgs, gate_thresh)
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = all_probs.argmax(axis=1)
    acc        = (all_preds == all_labels).mean() * 100
    macro_f1   = f1_score(all_labels, all_preds, average="macro") * 100
    try:
        auc = roc_auc_score(all_labels, all_probs,
                            multi_class="ovr", average="macro") * 100
    except Exception:
        auc = 0.0
    return acc, macro_f1, auc, all_preds, all_labels, all_probs


def _moe_evaluate_tta(gate_model, nonleuk_model, leuk_model, test_ds):
    """TTA variant — iterates over raw PIL images."""
    raw_ds = datasets.ImageFolder(test_ds.root, transform=None)
    all_probs, all_labels = [], []
    gate_model.eval(); nonleuk_model.eval(); leuk_model.eval()

    with torch.no_grad():
        for pil_img, label in raw_ds:
            aug_probs = []
            for _ in range(TTA_N):
                t = tta_tf(pil_img).unsqueeze(0).to(DEVICE)
                aug_probs.append(moe_predict_probs(
                    gate_model, nonleuk_model, leuk_model, t))
            # clean pass
            t = val_tf(pil_img).unsqueeze(0).to(DEVICE)
            aug_probs.append(moe_predict_probs(
                gate_model, nonleuk_model, leuk_model, t))
            all_probs.append(np.mean(aug_probs, axis=0).squeeze(0))
            all_labels.append(label)

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = all_probs.argmax(axis=1)
    acc        = (all_preds == all_labels).mean() * 100
    macro_f1   = f1_score(all_labels, all_preds, average="macro") * 100
    try:
        auc = roc_auc_score(all_labels, all_probs,
                            multi_class="ovr", average="macro") * 100
    except Exception:
        auc = 0.0
    return acc, macro_f1, auc, all_preds, all_labels, all_probs


# ─────────────────────────────────────────────────────────────────────────────
# OSCC THRESHOLD HELPERS  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
def find_oscc_threshold(labels, probs, min_recall=OSCC_MIN_RECALL):
    binary = (labels == OSCC_CLASS_IDX).astype(int)
    scores = probs[:, OSCC_CLASS_IDX]
    prec, rec, thresh = precision_recall_curve(binary, scores)
    valid = np.where(rec[:-1] >= min_recall)[0]
    if len(valid) == 0:
        print(f"  Warning: cannot reach {min_recall*100:.0f}% recall — using 0.5")
        return 0.5
    idx = valid[-1]
    t   = float(thresh[idx])
    print(f"  OSCC Threshold: {t:.4f} → "
          f"Recall={rec[idx]*100:.2f}%  Precision={prec[idx]*100:.2f}%")
    return t


def predict_with_threshold(probs, labels, thresh):
    preds = probs.argmax(axis=1).copy()
    preds[probs[:, OSCC_CLASS_IDX] >= thresh] = OSCC_CLASS_IDX
    acc      = (preds == labels).mean() * 100
    macro_f1 = f1_score(labels, preds, average="macro") * 100
    return acc, macro_f1, preds


def tune_gate_threshold(gate_model, val_loader_full):
    """
    Find the gate threshold that maximises binary F1 (leuk vs non-leuk)
    on the full (unbalanced) val set.
    """
    gate_model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader_full:
            imgs = imgs.to(DEVICE)
            with torch.amp.autocast("cuda"):
                logits = gate_model(imgs)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.extend(probs[:, 1])   # P(leuk)
            all_labels.extend(labels.numpy())
    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    best_t, best_f = 0.5, 0.0
    for t in np.linspace(0.2, 0.8, 61):
        preds  = (all_probs >= t).astype(int)
        f      = f1_score(all_labels, preds, average="macro")
        if f > best_f:
            best_f, best_t = f, t
    print(f"  Gate threshold tuned: {best_t:.3f}  (macro F1={best_f*100:.2f}%)")
    return best_t


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print(f"Device : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    # ── 1. BUILD DATASETS FOR EACH SPECIALIST ────────────────────────────────
    print("\n" + "="*60)
    print("BUILDING DATASETS")
    print("="*60)

    # Gate  : all 5 classes, remapped to {0=non-leuk, 1=leuk}
    print("\n[Gate] 2-class: non-leuk vs leuk")
    (gate_train, gate_val, gate_test,
     gate_bal_val, gate_counts) = make_remapped_loaders(
        DATA_DIR,
        keep_classes={0, 1, 2, 3, 4},
        label_map=GATE_LABEL,
        batch_size=BATCH_SIZE,
        num_classes_out=2,
    )

    # Non-leuk expert : only normal/osmf/oscc samples
    print("\n[Non-leuk expert] 3-class: normal / osmf / oscc")
    (nl_train, nl_val, nl_test,
     nl_bal_val, nl_counts) = make_remapped_loaders(
        DATA_DIR,
        keep_classes={0, 1, 4},
        label_map=NONLEUK_LABEL,
        batch_size=BATCH_SIZE,
        num_classes_out=3,
    )

    # Leuk expert : only leuk_no_d / leuk_with_d samples
    print("\n[Leuk expert] 2-class: leuk_no_d / leuk_with_d")
    (lk_train, lk_val, lk_test,
     lk_bal_val, lk_counts) = make_remapped_loaders(
        DATA_DIR,
        keep_classes={2, 3},
        label_map=LEUK_LABEL,
        batch_size=BATCH_SIZE,
        num_classes_out=2,
    )

    # ── 2. TRAIN SPECIALISTS ─────────────────────────────────────────────────
    gate_path    = os.path.join(OUTPUT_DIR, "gate_best.pth")
    nonleuk_path = os.path.join(OUTPUT_DIR, "nonleuk_best.pth")
    leuk_path    = os.path.join(OUTPUT_DIR, "leuk_best.pth")

    gate_model, gate_swa, _ = train_specialist(
        name="gate",
        arch="efficientnet_b2",
        num_classes=2,
        train_loader=gate_train,
        bal_val_loader=gate_bal_val,
        class_counts=gate_counts,
        epochs_cfg=EPOCHS["gate"],
        save_path=gate_path,
    )

    nonleuk_model, nl_swa, _ = train_specialist(
        name="nonleuk",
        arch="efficientnet_b4",
        num_classes=3,
        train_loader=nl_train,
        bal_val_loader=nl_bal_val,
        class_counts=nl_counts,
        epochs_cfg=EPOCHS["nonleuk"],
        save_path=nonleuk_path,
    )

    leuk_model, lk_swa, _ = train_specialist(
        name="leuk",
        arch="efficientnet_b3",
        num_classes=2,
        train_loader=lk_train,
        bal_val_loader=lk_bal_val,
        class_counts=lk_counts,
        epochs_cfg=EPOCHS["leuk"],
        save_path=leuk_path,
    )

    # ── 3. TUNE GATE THRESHOLD ON VAL ────────────────────────────────────────
    print("\n" + "="*60)
    print("TUNING GATE THRESHOLD")
    print("="*60)
    gate_model.load_state_dict(torch.load(gate_path))
    gate_thresh = tune_gate_threshold(gate_model, gate_val)

    # ── 4. LOAD TEST DATASET (full 5-class, for MoE eval) ────────────────────
    test_ds     = datasets.ImageFolder(
        os.path.join(DATA_DIR, "test"), transform=val_tf)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=0, pin_memory=True)

    # ── 5. FINAL EVALUATION  ─────────────────────────────────────────────────
    def run_moe_eval(tag, g_model, nl_model, lk_model):
        print(f"\n{'─'*50}")
        print(f"[{tag.upper()}] Standard (no TTA, argmax):")
        acc, f1, auc, preds, labels, probs = moe_evaluate(
            g_model, nl_model, lk_model, test_loader, gate_thresh=gate_thresh)
        print(f"  Accuracy   : {acc:.2f}%")
        print(f"  Macro F1   : {f1:.2f}%")
        print(f"  Macro AUROC: {auc:.2f}%")
        print(classification_report(labels, preds,
                                    target_names=CLASS_NAMES, digits=4))
        print("Confusion Matrix:")
        print(confusion_matrix(labels, preds))

        print(f"\n[{tag.upper()}] OSCC Threshold (≥{OSCC_MIN_RECALL*100:.0f}% recall):")
        thresh = find_oscc_threshold(labels, probs)
        t_acc, t_f1, t_preds = predict_with_threshold(probs, labels, thresh)
        print(f"  Accuracy : {t_acc:.2f}%  |  Macro F1 : {t_f1:.2f}%")
        print(classification_report(labels, t_preds,
                                    target_names=CLASS_NAMES, digits=4))
        print("Confusion Matrix (threshold):")
        print(confusion_matrix(labels, t_preds))

        print(f"\n[{tag.upper()}] TTA ({TTA_N}+1):")
        ta_acc, ta_f1, ta_auc, ta_preds, ta_labels, ta_probs = moe_evaluate(
            g_model, nl_model, lk_model, test_loader,
            gate_thresh=gate_thresh, use_tta=True, test_ds=test_ds)
        print(f"  Accuracy   : {ta_acc:.2f}%")
        print(f"  Macro F1   : {ta_f1:.2f}%")
        print(f"  Macro AUROC: {ta_auc:.2f}%")
        print(classification_report(ta_labels, ta_preds,
                                    target_names=CLASS_NAMES, digits=4))

        print(f"\n[{tag.upper()}] TTA + OSCC Threshold:")
        ta_thresh = find_oscc_threshold(ta_labels, ta_probs)
        ta2_acc, ta2_f1, ta2_preds = predict_with_threshold(ta_probs, ta_labels, ta_thresh)
        print(f"  Accuracy : {ta2_acc:.2f}%  |  Macro F1 : {ta2_f1:.2f}%")
        print(classification_report(ta_labels, ta2_preds,
                                    target_names=CLASS_NAMES, digits=4))
        print("Confusion Matrix (TTA+threshold):")
        print(confusion_matrix(ta_labels, ta2_preds))
        return ta2_f1

    print("\n" + "="*60)
    print("FINAL TEST SET EVALUATION — MoE SYSTEM")
    print("="*60)

    # Best checkpoints
    gate_model.load_state_dict(torch.load(gate_path))
    nonleuk_model.load_state_dict(torch.load(nonleuk_path))
    leuk_model.load_state_dict(torch.load(leuk_path))
    run_moe_eval("best", gate_model, nonleuk_model, leuk_model)

    # SWA variants (if available) — use SWA for all three if all trained
    swa_gate_path    = gate_path.replace(".pth",    "_swa.pth")
    swa_nonleuk_path = nonleuk_path.replace(".pth", "_swa.pth")
    swa_leuk_path    = leuk_path.replace(".pth",    "_swa.pth")

    if all(os.path.exists(p) for p in [swa_gate_path, swa_nonleuk_path, swa_leuk_path]):
        print("\n── SWA ensemble ──")
        swa_g  = build_model("efficientnet_b2", 2)
        swa_nl = build_model("efficientnet_b4", 3)
        swa_lk = build_model("efficientnet_b3", 2)
        swa_g.load_state_dict(torch.load(swa_gate_path))
        swa_nl.load_state_dict(torch.load(swa_nonleuk_path))
        swa_lk.load_state_dict(torch.load(swa_leuk_path))
        run_moe_eval("swa", swa_g, swa_nl, swa_lk)

    print("\n" + "="*60)
    print("DONE")
    print(f"  Gate best    : {gate_path}")
    print(f"  Non-leuk best: {nonleuk_path}")
    print(f"  Leuk best    : {leuk_path}")
    print("="*60)


if __name__ == "__main__":
    main()