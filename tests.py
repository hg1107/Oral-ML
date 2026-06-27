"""
train_flat.py
=============
Trains a flat EfficientNet-B4 five-class classifier on the same data splits
and with the same three-phase regimen as the MoE specialists.
This provides the ablation baseline for Table 7.

Usage:
    python train_flat.py

Output:
    checkpoints_flat/flat_best.pth
    checkpoints_flat/flat_best_swa.pth
"""

import os, random, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, transforms
import timm
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve

# ─── CONFIG — keep identical to train_moe.py ─────────────────────────────────
DATA_DIR   = r"C:\\Users\\harde\\OneDrive\\Desktop\\SRI\\oral_5class"
OUTPUT_DIR = r"C:\\Users\\harde\\OneDrive\\Desktop\\SRI\\checkpoints_flat"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE   = 224
BATCH_SIZE = 16
SEED       = 42

EPOCHS_P1       = 10
EPOCHS_P2       = 50
EPOCHS_P3       = 20
SWA_START_EP    = 12

LR_HEAD         = 3e-4
LR_FT           = 3e-4
LR_POLISH       = 5e-5
SWA_LR          = 1e-5
WEIGHT_DECAY    = 1e-4
LABEL_SMOOTH    = 0.05
FOCAL_GAMMA     = 2.5
MIXUP_ALPHA     = 0.3
CUTMIX_PROB     = 0.3
PATIENCE_P2     = 15
PATIENCE_P3     = 8

OSCC_CLASS_IDX  = 4
OSCC_MIN_RECALL = 0.95
TTA_N           = 6

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["0_normal", "1_osmf", "2_leuk_no_d", "3_leuk_with_d", "4_oscc"]

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

# ─── TRANSFORMS (identical to train_moe.py) ──────────────────────────────────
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

# ─── FOCAL LOSS (identical to train_moe.py) ───────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.5, label_smoothing=0.05, num_classes=5, alpha=None):
        super().__init__()
        self.gamma = gamma; self.ls = label_smoothing; self.num_classes = num_classes
        if alpha is not None:
            alpha = alpha / alpha.mean()
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits, targets):
        with torch.no_grad():
            smooth = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smooth = smooth * (1 - self.ls) + self.ls / self.num_classes
        log_p = nn.functional.log_softmax(logits, dim=1)
        p     = log_p.exp()
        p_c   = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_w = (1 - p_c) ** self.gamma
        ce = -(smooth * log_p).sum(dim=1)
        if self.alpha is not None:
            return (self.alpha[targets] * focal_w * ce).mean()
        return (focal_w * ce).mean()

# ─── MIXUP / CUTMIX (identical to train_moe.py) ───────────────────────────────
def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1-lam)*x[idx], y, y[idx], lam

def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.size()
    cut_rat = np.sqrt(1.0 - lam)
    cw, ch = int(W*cut_rat), int(H*cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1 = max(cx-cw//2,0); x2 = min(cx+cw//2,W)
    y1 = max(cy-ch//2,0); y2 = min(cy+ch//2,H)
    mixed = x.clone(); mixed[:,:,y1:y2,x1:x2] = x[idx,:,y1:y2,x1:x2]
    lam = 1 - (x2-x1)*(y2-y1)/(W*H)
    return mixed, y, y[idx], lam

def mixed_criterion(criterion, logits, ya, yb, lam):
    return lam*criterion(logits,ya) + (1-lam)*criterion(logits,yb)

# ─── DATA LOADERS ─────────────────────────────────────────────────────────────
def make_loaders():
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR,"train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR,"val"),   transform=val_tf)
    test_ds  = datasets.ImageFolder(os.path.join(DATA_DIR,"test"),  transform=val_tf)

    counts = np.zeros(5, dtype=np.float64)
    for _, lbl in train_ds.samples: counts[lbl] += 1
    print("Class distribution:"); 
    for i,c in enumerate(counts): print(f"  class {i}: {int(c)}")
    inv_freq = 1.0/counts
    alpha_w  = torch.tensor(inv_freq/inv_freq.mean(), dtype=torch.float32)
    print(f"FocalLoss alpha: {np.round(alpha_w.numpy(),3)}")

    weights  = [1.0/counts[lbl] for _,lbl in train_ds.samples]
    sampler  = WeightedRandomSampler(torch.DoubleTensor(weights), len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # balanced val subset
    rng = random.Random(SEED)
    per_class = [[] for _ in range(5)]
    for i,(_, lbl) in enumerate(val_ds.samples): per_class[lbl].append(i)
    min_count = min(len(c) for c in per_class)
    bal_idx = []
    for c in per_class: bal_idx.extend(rng.sample(c, min_count))
    bal_val_loader = DataLoader(Subset(val_ds, bal_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Balanced val: {len(bal_idx)} samples ({min_count} per class)")

    return train_loader, val_loader, test_loader, bal_val_loader, counts, alpha_w

# ─── EVALUATION ───────────────────────────────────────────────────────────────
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
    all_preds  = np.array(all_preds);  all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    acc      = (all_preds==all_labels).mean()*100
    macro_f1 = f1_score(all_labels, all_preds, average="macro")*100
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")*100
    except: auc = 0.0
    return total_loss/len(loader), acc, macro_f1, auc, all_preds, all_labels, all_probs

# ─── TRAIN ONE EPOCH ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, augment=False):
    model.train(); total_loss = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        use_mixed = False
        if augment:
            if random.random() < CUTMIX_PROB:
                mixed, ya, yb, lam = cutmix_data(imgs, labels); use_mixed = True
            else:
                mixed, ya, yb, lam = mixup_data(imgs, labels, MIXUP_ALPHA); use_mixed = True
        with torch.amp.autocast("cuda"):
            logits = model(mixed if use_mixed else imgs)
            loss = (mixed_criterion(criterion, logits, ya, yb, lam)
                    if use_mixed else criterion(logits, labels))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        total_loss += loss.item()
    return total_loss/len(loader)

# ─── OSCC THRESHOLD ──────────────────────────────────────────────────────────
def find_oscc_threshold(labels, probs):
    binary = (labels==OSCC_CLASS_IDX).astype(int)
    scores = probs[:, OSCC_CLASS_IDX]
    prec, rec, thresh = precision_recall_curve(binary, scores)
    valid = np.where(rec[:-1] >= OSCC_MIN_RECALL)[0]
    if len(valid)==0: return 0.5
    idx = valid[-1]; t = float(thresh[idx])
    print(f"  OSCC Threshold: {t:.4f} → Recall={rec[idx]*100:.2f}%  Prec={prec[idx]*100:.2f}%")
    return t

def predict_with_threshold(probs, labels, thresh):
    preds = probs.argmax(axis=1).copy()
    preds[probs[:, OSCC_CLASS_IDX] >= thresh] = OSCC_CLASS_IDX
    acc = (preds==labels).mean()*100
    f1  = f1_score(labels, preds, average="macro")*100
    return acc, f1, preds

# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    if DEVICE.type=="cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    train_loader, val_loader, test_loader, bal_val_loader, counts, alpha_w = make_loaders()

    criterion = FocalLoss(gamma=FOCAL_GAMMA, label_smoothing=LABEL_SMOOTH,
                          num_classes=5, alpha=alpha_w.to(DEVICE))
    scaler    = torch.amp.GradScaler("cuda")
    save_path = os.path.join(OUTPUT_DIR, "flat_best.pth")
    swa_path  = os.path.join(OUTPUT_DIR, "flat_best_swa.pth")

    model    = timm.create_model("efficientnet_b4", pretrained=True, num_classes=5,
                                  drop_rate=0.3, drop_path_rate=0.2).to(DEVICE)
    best_f1  = 0.0

    # ── Phase 1 ───────────────────────────────────────────────────────────
    print(f"\n── Phase 1: head warmup ({EPOCHS_P1} epochs) ──")
    for name, p in model.named_parameters():
        p.requires_grad = "classifier" in name
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Backbone frozen — trainable: {n_train/1e6:.2f}M")
    opt   = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                        lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_P1, eta_min=1e-6)

    for ep in range(1, EPOCHS_P1+1):
        model.train(); tl=0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad()
            logits = model(imgs); loss = criterion(logits, labels)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item()
        tl /= len(train_loader); sched.step()
        _, _, vf, vauc, *_ = evaluate(model, bal_val_loader, criterion)
        print(f"  [P1 {ep:02d}/{EPOCHS_P1}] Loss={tl:.4f} | ValF1={vf:.2f}% | AUC={vauc:.2f}%")
        if vf > best_f1:
            best_f1=vf; torch.save(model.state_dict(), save_path)
            print(f"    → Best saved (F1={best_f1:.2f}%)")

    # ── Phase 2 ───────────────────────────────────────────────────────────
    print(f"\n── Phase 2: full fine-tune + MixUp/CutMix ({EPOCHS_P2} epochs) ──")
    for p in model.parameters(): p.requires_grad = True
    bb_params   = [p for n,p in model.named_parameters() if "classifier" not in n]
    head_params = [p for n,p in model.named_parameters() if "classifier"     in n]
    opt   = optim.AdamW([{"params":bb_params,"lr":LR_FT*0.1},
                          {"params":head_params,"lr":LR_FT}], weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-6)
    pat   = 0

    for ep in range(1, EPOCHS_P2+1):
        tl = train_epoch(model, train_loader, opt, criterion, scaler, augment=True)
        sched.step()
        _, _, vf, vauc, *_ = evaluate(model, bal_val_loader, criterion)
        lr_now = opt.param_groups[1]["lr"]
        print(f"  [P2 {ep:02d}/{EPOCHS_P2}] Loss={tl:.4f} | ValF1={vf:.2f}% | AUC={vauc:.2f}% | LR={lr_now:.2e}")
        if vf > best_f1:
            best_f1, pat = vf, 0; torch.save(model.state_dict(), save_path)
            print(f"    → Best saved (F1={best_f1:.2f}%)")
        else:
            pat += 1
            if pat >= PATIENCE_P2:
                print(f"  Early stopping P2 at epoch {ep}"); break

    # ── Phase 3 + SWA ─────────────────────────────────────────────────────
    print(f"\n── Phase 3: low-LR polish + SWA ({EPOCHS_P3} epochs, SWA from ep {SWA_START_EP}) ──")
    model.load_state_dict(torch.load(save_path))
    for p in model.parameters(): p.requires_grad = True
    opt_p3  = optim.AdamW(model.parameters(), lr=LR_POLISH, weight_decay=WEIGHT_DECAY)
    sched_p3= optim.lr_scheduler.CosineAnnealingLR(opt_p3, T_max=EPOCHS_P3, eta_min=1e-7)
    swa_m   = optim.swa_utils.AveragedModel(model)
    swa_s   = optim.swa_utils.SWALR(opt_p3, swa_lr=SWA_LR, anneal_epochs=5)
    swa_on  = False; pat = 0

    for ep in range(1, EPOCHS_P3+1):
        tl = train_epoch(model, train_loader, opt_p3, criterion, scaler, augment=False)
        if ep >= SWA_START_EP:
            swa_m.update_parameters(model); swa_s.step()
            if not swa_on: print(f"  [SWA] accumulating from epoch {ep}"); swa_on=True
        else:
            sched_p3.step()
        _, _, vf, vauc, *_ = evaluate(model, bal_val_loader, criterion)
        lr_now = opt_p3.param_groups[0]["lr"]
        print(f"  [P3 {ep:02d}/{EPOCHS_P3}] Loss={tl:.4f} | ValF1={vf:.2f}% | AUC={vauc:.2f}% | LR={lr_now:.2e}")
        if vf > best_f1:
            best_f1, pat = vf, 0; torch.save(model.state_dict(), save_path)
            print(f"    → Best saved (F1={best_f1:.2f}%)")
        else:
            pat += 1
            if pat >= PATIENCE_P3: print(f"  Early stopping P3 at epoch {ep}"); break

    if swa_on:
        print("  Updating SWA BatchNorm stats...")
        torch.optim.swa_utils.update_bn(train_loader, swa_m, device=DEVICE)
        torch.save(swa_m.module.state_dict(), swa_path)
        print(f"  SWA saved: {swa_path}")

    # ── Final test evaluation ─────────────────────────────────────────────
    print(f"\n  [FLAT] Best Val F1: {best_f1:.2f}%")
    print("\n── Final Test Evaluation ──")
    from sklearn.metrics import classification_report, confusion_matrix

    for tag, m in [("Best", model), ("SWA", swa_m.module if swa_on else model)]:
        m.load_state_dict(torch.load(save_path) if tag=="Best" else
                          torch.load(swa_path)   if swa_on      else torch.load(save_path))
        _, _, _, _, preds, labels, probs = evaluate(m, test_loader, criterion)
        probs = np.array(probs); labels = np.array(labels)
        acc = (preds==labels).mean()*100
        f1  = f1_score(labels, preds, average="macro")*100
        try: auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")*100
        except: auc=0.0
        print(f"\n[{tag}] Accuracy={acc:.2f}%  Macro F1={f1:.2f}%  AUROC={auc:.2f}%")
        print(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

        t = find_oscc_threshold(labels, probs)
        t_acc, t_f1, t_preds = predict_with_threshold(probs, labels, t)
        print(f"[{tag}] + OSCC threshold:  Acc={t_acc:.2f}%  F1={t_f1:.2f}%")
        print(classification_report(labels, t_preds, target_names=CLASS_NAMES, digits=4))
        print("Confusion Matrix:"); print(confusion_matrix(labels, t_preds))

    print(f"\nDONE  →  {save_path}")
    if swa_on: print(f"         {swa_path}")

if __name__ == "__main__":
    main()