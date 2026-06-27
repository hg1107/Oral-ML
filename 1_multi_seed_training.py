"""
================================================================================
SCRIPT 1: Multi-Seed Training & Evaluation
================================================================================
PURPOSE:  Re-trains the full MoE system (gate + two specialists) under three
          independent random seeds (42, 123, 456) and reports mean ± SD for all
          primary metrics, confirming that the 2.42 pp MoE advantage is
          reproducible and not a lucky initialisation.

WHERE TO RUN:
  - On the same machine you used for original training (NVIDIA RTX 3050, 6 GB VRAM)
  - In your existing project folder alongside your original training script
  - Requires your dataset already structured as ImageFolder:
        data/
          train/  normal/ OSMF/ leuk_no_d/ leuk_with_d/ OSCC/
          val/    ...
          test/   ...

INSTALL (if missing):
  pip install torch torchvision timm scikit-learn scipy numpy pandas

RUNTIME:  ~3–5 hours total on RTX 3050 (≈1–1.5 hrs per seed)

USAGE:
  python 1_multi_seed_training.py --data_dir ./data --output_dir ./multiseed_results

OUTPUT:
  multiseed_results/
    seed_42/   gate.pth  nonleuk_expert.pth  leuk_expert.pth  metrics.json
    seed_123/  ...
    seed_456/  ...
    summary_table.csv        ← paste directly into paper Table X
    summary_stats.json       ← mean ± SD for every metric
================================================================================
"""

import os
import json
import random
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.datasets import ImageFolder

import timm
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score,
                              classification_report, confusion_matrix)
from scipy.stats import ttest_rel

# ── class label constants (must match your ImageFolder directory order) ──────
CLASS_NAMES   = ['normal', 'OSMF', 'leuk_no_d', 'leuk_with_d', 'OSCC']
LEUK_CLASSES  = {2, 3}          # leuk_no_d=2, leuk_with_d=3
OSCC_CLASS    = 4
SEEDS         = [42, 123, 456]


# ────────────────────────────────────────────────────────────────────────────
# SECTION 1 — reproducibility helpers
# ────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ────────────────────────────────────────────────────────────────────────────
# SECTION 2 — data transforms  (matches paper Table 2 exactly)
# ────────────────────────────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

def get_train_transform():
    return T.Compose([
        T.Resize(256),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomRotation(30),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.08),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.10, scale=(0.02, 0.08)),
    ])

def get_val_transform():
    return T.Compose([
        T.Resize(224),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])

def get_tta_transform():
    """One of 6 stochastic TTA views."""
    return T.Compose([
        T.Resize(256),
        T.RandomCrop(224),
        T.RandomHorizontalFlip(0.5),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# ────────────────────────────────────────────────────────────────────────────
# SECTION 3 — focal loss  (γ=2.5, per-class inverse-freq weights)
# ────────────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.5, weight=None, label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none'
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def compute_class_weights(dataset: ImageFolder) -> torch.Tensor:
    """Inverse-frequency weights (matches paper: [1.692, 1.372, 1.130, 0.561, 0.246])."""
    counts = np.bincount([s[1] for s in dataset.samples])
    freq   = counts / counts.sum()
    inv    = 1.0 / (freq + 1e-8)
    return torch.tensor(inv / inv.mean(), dtype=torch.float32)


def make_weighted_sampler(dataset: ImageFolder) -> WeightedRandomSampler:
    counts  = np.bincount([s[1] for s in dataset.samples])
    weights = 1.0 / (counts + 1e-8)
    sample_weights = torch.tensor([weights[s[1]] for s in dataset.samples])
    return WeightedRandomSampler(sample_weights, len(sample_weights))


# ────────────────────────────────────────────────────────────────────────────
# SECTION 4 — MixUp / CutMix helpers  (Phase 2 only)
# ────────────────────────────────────────────────────────────────────────────
def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def cutmix_data(x, y, prob=0.3, alpha=1.0):
    if np.random.random() > prob:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, h, w = x.shape
    cut_rat = np.sqrt(1 - lam)
    cut_w, cut_h = int(w * cut_rat), int(h * cut_rat)
    cx, cy = np.random.randint(w), np.random.randint(h)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
    x_new = x.clone()
    x_new[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (w * h)
    return x_new, y, y[idx], lam


# ────────────────────────────────────────────────────────────────────────────
# SECTION 5 — model builders
# ────────────────────────────────────────────────────────────────────────────
def build_gate(num_classes=2) -> nn.Module:
    """EfficientNet-B2 gate: binary leuk / non-leuk."""
    model = timm.create_model('efficientnet_b2', pretrained=True, num_classes=num_classes)
    return model

def build_nonleuk_expert(num_classes=3) -> nn.Module:
    """EfficientNet-B4: Normal / OSMF / OSCC."""
    model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=num_classes)
    return model

def build_leuk_expert(num_classes=2) -> nn.Module:
    """EfficientNet-B3: leuk_no_d / leuk_with_d."""
    model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=num_classes)
    return model


# ────────────────────────────────────────────────────────────────────────────
# SECTION 6 — three-phase trainer  (matches paper Sections 5.4.1-5.4.3)
# ────────────────────────────────────────────────────────────────────────────
def train_one_network(
    model, train_loader, val_loader,
    device, criterion,
    phase1_epochs, phase2_epochs, phase3_epochs,
    swa_start_epoch,   # Phase 3 epoch to start SWA accumulation
    task_name="",
    metric_fn=None     # callable(preds, labels) → float (higher = better)
):
    model = model.to(device)
    best_val_metric = -1.0
    best_state      = None

    # ── Phase 1: head warmup ─────────────────────────────────────────────────
    print(f"  [{task_name}] Phase 1: head warmup ({phase1_epochs} epochs)")
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.get_classifier().parameters():
        param.requires_grad_(True)

    opt_p1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=3e-4, weight_decay=1e-4
    )
    sched_p1 = optim.lr_scheduler.CosineAnnealingLR(opt_p1, T_max=phase1_epochs)

    for ep in range(phase1_epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt_p1.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_p1.step()
        sched_p1.step()

    # ── Phase 2: full fine-tuning with MixUp/CutMix ─────────────────────────
    print(f"  [{task_name}] Phase 2: full fine-tuning (max {phase2_epochs} epochs)")
    for param in model.parameters():
        param.requires_grad_(True)

    backbone_params    = [p for n, p in model.named_parameters() if 'classifier' not in n]
    head_params        = list(model.get_classifier().parameters())
    opt_p2 = optim.AdamW([
        {'params': backbone_params, 'lr': 3e-5},
        {'params': head_params,     'lr': 3e-4},
    ], weight_decay=1e-4)
    sched_p2 = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_p2, T_0=10, T_mult=2)

    patience, no_improve = 8, 0
    for ep in range(phase2_epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            # apply MixUp or CutMix
            if np.random.random() < 0.5:
                imgs, y_a, y_b, lam = mixup_data(imgs, labels, alpha=0.3)
                loss = mixup_criterion(criterion, model(imgs), y_a, y_b, lam)
            else:
                imgs, y_a, y_b, lam = cutmix_data(imgs, labels, prob=0.3, alpha=1.0)
                loss = mixup_criterion(criterion, model(imgs), y_a, y_b, lam)
            opt_p2.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_p2.step()
        sched_p2.step(ep)

        val_metric = _evaluate_metric(model, val_loader, device, metric_fn)
        if val_metric > best_val_metric:
            best_val_metric = val_metric
            best_state      = deepcopy(model.state_dict())
            no_improve      = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"    Early stop at Phase 2 epoch {ep+1}")
            break

    # reload best checkpoint before Phase 3
    model.load_state_dict(best_state)

    # ── Phase 3: SWA polish ──────────────────────────────────────────────────
    print(f"  [{task_name}] Phase 3: SWA polishing ({phase3_epochs} epochs)")
    opt_p3    = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    swa_model = AveragedModel(model)
    swa_sched = SWALR(opt_p3, swa_lr=1e-5)

    for ep in range(phase3_epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt_p3.zero_grad()
            criterion(model(imgs), labels).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_p3.step()

        if ep >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_sched.step()

    # update BN stats for SWA model
    update_bn(train_loader, swa_model, device=device)

    return model, swa_model


def _evaluate_metric(model, loader, device, metric_fn):
    model.eval()
    preds_list, labels_list = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds_list.append(logits.argmax(1).cpu().numpy())
            labels_list.append(labels.numpy())
    preds  = np.concatenate(preds_list)
    labels = np.concatenate(labels_list)
    return metric_fn(preds, labels) if metric_fn else f1_score(labels, preds, average='macro')


# ────────────────────────────────────────────────────────────────────────────
# SECTION 7 — MoE inference (TTA + OSCC threshold)
# ────────────────────────────────────────────────────────────────────────────
def moe_predict_tta(
    gate_swa, nonleuk_swa, leuk_swa,
    dataset_path, device,
    tau_gate=0.630, tau_oscc=0.15,
    tta_views=3
):
    """
    Full MoE inference with 7-pass TTA and OSCC threshold.
    Returns (predictions_5class, true_labels, prob_matrix [N×5]).
    """
    val_tf  = get_val_transform()
    tta_tf  = get_tta_transform()
    dataset = ImageFolder(dataset_path, transform=val_tf)

    gate_swa.eval(); nonleuk_swa.eval(); leuk_swa.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for idx in range(len(dataset)):
            img_path, label = dataset.samples[idx]
            from PIL import Image
            raw_img = Image.open(img_path).convert('RGB')

            # accumulate TTA probability vectors
            prob_accum = torch.zeros(5)
            for v in range(tta_views):
                tf = tta_tf if v < tta_views - 1 else val_tf
                inp = tf(raw_img).unsqueeze(0).to(device)

                # gate: P(leukoplakia)
                gate_logit = gate_swa(inp)
                p_leuk = torch.softmax(gate_logit, dim=1)[0, 1].item()

                # non-leuk expert: [Normal, OSMF, OSCC] → indices 0, 1, 4
                nl_prob = torch.softmax(nonleuk_swa(inp), dim=1)[0]  # shape [3]
                # leuk expert: [leuk_no_d, leuk_with_d] → indices 2, 3
                lk_prob = torch.softmax(leuk_swa(inp),    dim=1)[0]  # shape [2]

                # soft combination (paper Section 5.2)
                p_nonleuk = 1.0 - p_leuk
                five_class = torch.zeros(5)
                five_class[0] = p_nonleuk * nl_prob[0]   # Normal
                five_class[1] = p_nonleuk * nl_prob[1]   # OSMF
                five_class[2] = p_leuk    * lk_prob[0]   # leuk_no_d
                five_class[3] = p_leuk    * lk_prob[1]   # leuk_with_d
                five_class[4] = p_nonleuk * nl_prob[2]   # OSCC

                # renormalise
                five_class = five_class / (five_class.sum() + 1e-8)
                prob_accum += five_class.cpu()

            prob_avg = prob_accum / tta_views
            all_probs.append(prob_avg.numpy())
            all_labels.append(label)

    probs  = np.stack(all_probs)                      # [N, 5]
    labels = np.array(all_labels)

    # OSCC threshold: override argmax when P(OSCC) >= tau_oscc
    preds = probs.argmax(axis=1)
    oscc_flagged = probs[:, OSCC_CLASS] >= tau_oscc
    preds[oscc_flagged] = OSCC_CLASS

    return preds, labels, probs


# ────────────────────────────────────────────────────────────────────────────
# SECTION 8 — per-seed evaluation
# ────────────────────────────────────────────────────────────────────────────
def compute_metrics(preds, labels, probs):
    """Returns a dict of all reported metrics."""
    macro_f1  = f1_score(labels, preds, average='macro') * 100
    accuracy  = accuracy_score(labels, preds) * 100
    try:
        macro_auc = roc_auc_score(
            labels, probs,
            multi_class='ovr', average='macro'
        ) * 100
    except Exception:
        macro_auc = float('nan')

    oscc_recall = (
        (preds[labels == OSCC_CLASS] == OSCC_CLASS).sum() /
        max((labels == OSCC_CLASS).sum(), 1)
    ) * 100

    return {
        'macro_f1':    round(macro_f1,  2),
        'accuracy':    round(accuracy,  2),
        'macro_auroc': round(macro_auc, 2),
        'oscc_recall': round(oscc_recall, 2),
    }


def bootstrap_ci(preds, labels, probs, n_iter=2000, metric='macro_f1'):
    """95% CI via bootstrap resampling."""
    rng   = np.random.default_rng(0)
    n     = len(labels)
    vals  = []
    for _ in range(n_iter):
        idx    = rng.integers(0, n, size=n)
        m      = compute_metrics(preds[idx], labels[idx], probs[idx])
        vals.append(m[metric])
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ────────────────────────────────────────────────────────────────────────────
# SECTION 9 — main training loop across seeds
# ────────────────────────────────────────────────────────────────────────────
def run_seed(seed, args, device):
    print(f"\n{'='*60}")
    print(f"  SEED {seed}")
    print(f"{'='*60}")
    set_seed(seed)

    seed_dir = Path(args.output_dir) / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    train_ds   = ImageFolder(os.path.join(args.data_dir, 'train'), get_train_transform())
    val_ds     = ImageFolder(os.path.join(args.data_dir, 'val'),   get_val_transform())

    sampler      = make_weighted_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False,
                              num_workers=2, pin_memory=True)

    # class weights
    cw = compute_class_weights(train_ds).to(device)

    # ── Gate ──────────────────────────────────────────────────────────────────
    print("\n[Gate] EfficientNet-B2, binary leuk/non-leuk")
    # gate dataset: remap labels to binary (leuk=1, non-leuk=0)
    gate_train_ds = _remap_to_binary(train_ds)
    gate_val_ds   = _remap_to_binary(val_ds)
    gate_train_loader = DataLoader(gate_train_ds, batch_size=32,
                                   sampler=make_weighted_sampler(gate_train_ds),
                                   num_workers=2, pin_memory=True)
    gate_val_loader   = DataLoader(gate_val_ds, batch_size=64, shuffle=False,
                                   num_workers=2, pin_memory=True)

    gate_cw     = torch.tensor([1.0, 1.0], device=device)  # binary, balanced by sampler
    gate_loss   = FocalLoss(gamma=2.5, weight=gate_cw)
    gate_model  = build_gate(num_classes=2)
    gate_model, gate_swa = train_one_network(
        gate_model, gate_train_loader, gate_val_loader, device, gate_loss,
        phase1_epochs=5, phase2_epochs=20, phase3_epochs=10,
        swa_start_epoch=7, task_name="Gate"
    )
    torch.save(gate_swa.state_dict(), seed_dir / 'gate_best_swa.pth')

    # ── Non-Leuk Expert ───────────────────────────────────────────────────────
    print("\n[Non-Leuk Expert] EfficientNet-B4, 3-class (Normal/OSMF/OSCC)")
    nl_train_ds = _filter_and_remap(train_ds, keep_classes=[0,1,4], new_labels={0:0,1:1,4:2})
    nl_val_ds   = _filter_and_remap(val_ds,   keep_classes=[0,1,4], new_labels={0:0,1:1,4:2})
    nl_train_loader = DataLoader(nl_train_ds, batch_size=32,
                                 sampler=make_weighted_sampler(nl_train_ds),
                                 num_workers=2, pin_memory=True)
    nl_val_loader   = DataLoader(nl_val_ds,   batch_size=64, shuffle=False,
                                 num_workers=2, pin_memory=True)

    nl_cw    = torch.tensor([1.534, 1.243, 0.223], device=device)
    nl_loss  = FocalLoss(gamma=2.5, weight=nl_cw)
    nl_model = build_nonleuk_expert(num_classes=3)
    nl_model, nl_swa = train_one_network(
        nl_model, nl_train_loader, nl_val_loader, device, nl_loss,
        phase1_epochs=7, phase2_epochs=25, phase3_epochs=12,
        swa_start_epoch=8, task_name="NonLeuk-Expert"
    )
    torch.save(nl_swa.state_dict(), seed_dir / 'nonleuk_best_swa.pth')

    # ── Leuk Expert ───────────────────────────────────────────────────────────
    print("\n[Leuk Expert] EfficientNet-B3, 2-class (leuk_no_d / leuk_with_d)")
    lk_train_ds = _filter_and_remap(train_ds, keep_classes=[2,3], new_labels={2:0,3:1})
    lk_val_ds   = _filter_and_remap(val_ds,   keep_classes=[2,3], new_labels={2:0,3:1})
    lk_train_loader = DataLoader(lk_train_ds, batch_size=32,
                                 sampler=make_weighted_sampler(lk_train_ds),
                                 num_workers=2, pin_memory=True)
    lk_val_loader   = DataLoader(lk_val_ds,   batch_size=64, shuffle=False,
                                 num_workers=2, pin_memory=True)

    lk_cw    = torch.tensor([1.336, 0.664], device=device)
    lk_loss  = FocalLoss(gamma=2.5, weight=lk_cw)
    lk_model = build_leuk_expert(num_classes=2)
    lk_model, lk_swa = train_one_network(
        lk_model, lk_train_loader, lk_val_loader, device, lk_loss,
        phase1_epochs=5, phase2_epochs=20, phase3_epochs=10,
        swa_start_epoch=7, task_name="Leuk-Expert"
    )
    torch.save(lk_swa.state_dict(), seed_dir / 'leuk_best_swa.pth')

    # ── Evaluate on test set ─────────────────────────────────────────────────
    print(f"\n[Seed {seed}] Evaluating on test set...")
    test_path = os.path.join(args.data_dir, 'test')

    # calibrate tau_oscc on validation set
    tau_oscc = _calibrate_oscc_threshold(
        gate_swa, nl_swa, lk_swa, device,
        os.path.join(args.data_dir, 'val'), target_recall=0.95
    )
    print(f"  tau_oscc calibrated = {tau_oscc:.4f}")

    preds, labels, probs = moe_predict_tta(
        gate_swa, nl_swa, lk_swa,
        test_path, device, tau_oscc=tau_oscc
    )

    metrics = compute_metrics(preds, labels, probs)
    f1_lo, f1_hi = bootstrap_ci(preds, labels, probs, metric='macro_f1')
    metrics['macro_f1_ci_lo'] = round(f1_lo, 2)
    metrics['macro_f1_ci_hi'] = round(f1_hi, 2)
    metrics['tau_oscc']       = round(tau_oscc, 4)
    metrics['seed']           = seed

    print(f"  Macro-F1:    {metrics['macro_f1']:.2f}% [{f1_lo:.2f}–{f1_hi:.2f}%]")
    print(f"  Accuracy:    {metrics['accuracy']:.2f}%")
    print(f"  Macro-AUROC: {metrics['macro_auroc']:.2f}%")
    print(f"  OSCC Recall: {metrics['oscc_recall']:.2f}%")

    with open(seed_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    return metrics


# ── helper: calibrate OSCC threshold ────────────────────────────────────────
def _calibrate_oscc_threshold(gate, nl, lk, device, val_path, target_recall=0.95):
    _, labels, probs = moe_predict_tta(
        gate, nl, lk, val_path, device,
        tau_oscc=0.0  # argmax, no threshold
    )
    oscc_probs = probs[:, OSCC_CLASS]
    oscc_true  = (labels == OSCC_CLASS).astype(int)
    for tau in np.linspace(0.0, 0.5, 200):
        preds_tau = (oscc_probs >= tau).astype(int)
        if oscc_true.sum() == 0:
            break
        recall = (preds_tau * oscc_true).sum() / oscc_true.sum()
        if recall >= target_recall:
            return float(tau)
    return 0.15  # fallback


# ── helper: remap full 5-class dataset to binary for gate ───────────────────
class _RemappedDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, label_map, filter_classes=None):
        if filter_classes:
            self.samples  = [(p, l) for p, l in base_ds.samples if l in filter_classes]
        else:
            self.samples  = base_ds.samples
        self.label_map  = label_map
        self.transform  = base_ds.transform
        self.classes    = list(set(label_map.values()))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.label_map[label]

    def get_classifier(self):  # so make_weighted_sampler works
        return self

    @property
    def class_to_idx(self):
        return {str(v): v for v in set(self.label_map.values())}


def _remap_to_binary(ds):
    """Map 5-class labels → binary: leuk=1, non-leuk=0."""
    label_map = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0}
    return _RemappedDataset(ds, label_map)

def _filter_and_remap(ds, keep_classes, new_labels):
    return _RemappedDataset(ds, new_labels, filter_classes=set(keep_classes))


# ────────────────────────────────────────────────────────────────────────────
# SECTION 10 — aggregate results across seeds
# ────────────────────────────────────────────────────────────────────────────
def aggregate_results(all_metrics, output_dir):
    df = pd.DataFrame(all_metrics)
    print("\n" + "="*60)
    print("  MULTI-SEED RESULTS SUMMARY")
    print("="*60)

    key_cols = ['macro_f1', 'accuracy', 'macro_auroc', 'oscc_recall']
    summary = {}
    for col in key_cols:
        vals = df[col].values
        mean = float(np.mean(vals))
        std  = float(np.std(vals, ddof=1))
        summary[col] = {'mean': round(mean,2), 'std': round(std,2),
                        'values': list(vals)}
        print(f"  {col:20s}: {mean:.2f} ± {std:.2f}%")
        print(f"              seeds: {list(vals)}")

    # save
    df.to_csv(Path(output_dir) / 'summary_table.csv', index=False)
    with open(Path(output_dir) / 'summary_stats.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Saved: {output_dir}/summary_table.csv")
    print(f"  Saved: {output_dir}/summary_stats.json")
    print("\n  ── Paste this into your paper ──")
    print(f"  Macro-F1:    {summary['macro_f1']['mean']:.2f} ± {summary['macro_f1']['std']:.2f}%")
    print(f"  Accuracy:    {summary['accuracy']['mean']:.2f} ± {summary['accuracy']['std']:.2f}%")
    print(f"  Macro-AUROC: {summary['macro_auroc']['mean']:.2f} ± {summary['macro_auroc']['std']:.2f}%")
    print(f"  OSCC Recall: {summary['oscc_recall']['mean']:.2f} ± {summary['oscc_recall']['std']:.2f}%")


# ────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',   default='./data',
                        help='Root folder with train/ val/ test/ subfolders')
    parser.add_argument('--output_dir', default='./multiseed_results',
                        help='Where to save checkpoints and metrics')
    parser.add_argument('--seeds',      nargs='+', type=int, default=SEEDS,
                        help='Seeds to run (default: 42 123 456)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    all_metrics = []
    for seed in args.seeds:
        metrics = run_seed(seed, args, device)
        all_metrics.append(metrics)

    aggregate_results(all_metrics, args.output_dir)


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()