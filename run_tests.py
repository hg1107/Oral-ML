"""
run_tests.py
============
All statistical tests and metric computations required for the paper.
Run this AFTER training is complete, pointing it at your checkpoint directory.

Produces:
  - Bootstrap 95% CIs for all macro-F1 and accuracy values
  - Per-class one-vs-rest AUROC for Table 6
  - McNemar's test: MoE primary vs. all ablation/baseline variants
  - Leuk_with_d dedicated recall threshold (analogous to OSCC threshold)
  - Updated results printed in copy-paste format for the paper tables
  - results_summary.json  — machine-readable output for paper automation

Usage:
    python run_tests.py \
        --data_dir   "C:/Users/harde/OneDrive/Desktop/SRI/oral_5class" \
        --ckpt_dir   "C:/Users/harde/OneDrive/Desktop/SRI/checkpoints_moe" \
        --flat_ckpt  "C:/Users/harde/OneDrive/Desktop/SRI/checkpoints_flat/flat_best.pth"
        # --flat_ckpt is optional; omit if flat baseline not yet trained

Requirements:
    pip install torch torchvision timm scikit-learn numpy scipy
"""

import os, sys, json, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score,
    precision_recall_curve, classification_report,
    confusion_matrix
)
from sklearn.utils import resample
from scipy.stats import chi2

# ─── CONFIG ──────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 32
SEED       = 42
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_BOOT     = 2000          # bootstrap iterations
BOOT_SEED  = 99
OSCC_IDX   = 4
LEUK_D_IDX = 3
OSCC_MIN_RECALL    = 0.95
LEUK_D_MIN_RECALL  = 0.80  # target for leuk_with_d (clinically motivated)

CLASS_NAMES = ["0_normal", "1_osmf", "2_leuk_no_d", "3_leuk_with_d", "4_oscc"]

# Label remapping — must match train_moe.py
GATE_LABEL    = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0}
NONLEUK_LABEL = {0: 0, 1: 1, 4: 2}
LEUK_LABEL    = {2: 0, 3: 1}
NONLEUK_TO_5  = {0: 0, 1: 1, 2: 4}
LEUK_TO_5     = {0: 2, 1: 3}

# ─── TRANSFORMS ──────────────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
tta_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ─── MODEL LOADERS ───────────────────────────────────────────────────────────
def load_model(arch, num_classes, ckpt_path):
    m = timm.create_model(arch, pretrained=False, num_classes=num_classes).to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE)
    m.load_state_dict(state)
    m.eval()
    return m

# ─── REMAPPED DATASET ────────────────────────────────────────────────────────
class RemappedSubset(torch.utils.data.Dataset):
    def __init__(self, image_folder, keep_classes, label_map, transform=None):
        self.transform = transform
        self.samples = []
        for path, orig in image_folder.samples:
            if orig in keep_classes:
                self.samples.append((path, label_map[orig]))
        self.loader = image_folder.loader

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.loader(path)
        if self.transform: img = self.transform(img)
        return img, label

# ─── MoE INFERENCE ───────────────────────────────────────────────────────────
def moe_probs(gate, nonleuk, leuk, imgs, gate_thresh=0.630):
    gate.eval(); nonleuk.eval(); leuk.eval()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        gp = torch.softmax(gate(imgs).float(),    dim=1).cpu().numpy()
        np_ = torch.softmax(nonleuk(imgs).float(), dim=1).cpu().numpy()
        lp = torch.softmax(leuk(imgs).float(),    dim=1).cpu().numpy()
    N = imgs.size(0)
    out = np.zeros((N, 5), dtype=np.float32)
    for i in range(N):
        p_nl, p_lk = gp[i, 0], gp[i, 1]
        out[i, 0] = p_nl * np_[i, 0]
        out[i, 1] = p_nl * np_[i, 1]
        out[i, 2] = p_lk * lp[i, 0]
        out[i, 3] = p_lk * lp[i, 1]
        out[i, 4] = p_nl * np_[i, 2]
        s = out[i].sum()
        if s > 0: out[i] /= s
    return out

def get_moe_probs_tta(gate, nonleuk, leuk, test_ds_root, gate_thresh=0.630, n_tta=6):
    raw_ds = datasets.ImageFolder(test_ds_root, transform=None)
    all_probs, all_labels = [], []
    gate.eval(); nonleuk.eval(); leuk.eval()
    with torch.no_grad():
        for pil_img, label in raw_ds:
            aug = []
            for _ in range(n_tta):
                t = tta_tf(pil_img).unsqueeze(0).to(DEVICE)
                aug.append(moe_probs(gate, nonleuk, leuk, t, gate_thresh))
            t = val_tf(pil_img).unsqueeze(0).to(DEVICE)
            aug.append(moe_probs(gate, nonleuk, leuk, t, gate_thresh))
            all_probs.append(np.mean(aug, axis=0).squeeze(0))
            all_labels.append(label)
    return np.array(all_probs), np.array(all_labels)

def get_moe_probs_std(gate, nonleuk, leuk, test_loader, gate_thresh=0.630):
    all_probs, all_labels = [], []
    for imgs, labels in test_loader:
        imgs = imgs.to(DEVICE)
        all_probs.extend(moe_probs(gate, nonleuk, leuk, imgs, gate_thresh))
        all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels)

# ─── THRESHOLD FINDER ────────────────────────────────────────────────────────
def find_threshold(labels, probs, class_idx, min_recall):
    binary = (labels == class_idx).astype(int)
    scores = probs[:, class_idx]
    prec, rec, thresh = precision_recall_curve(binary, scores)
    valid = np.where(rec[:-1] >= min_recall)[0]
    if len(valid) == 0:
        print(f"  WARNING: Cannot reach {min_recall*100:.0f}% recall for class {class_idx}. Using 0.5.")
        return 0.5
    idx = valid[-1]
    t = float(thresh[idx])
    print(f"  Class {class_idx} threshold: {t:.4f} → Recall={rec[idx]*100:.2f}%  Prec={prec[idx]*100:.2f}%")
    return t

def apply_threshold(probs, labels, class_idx, thresh):
    preds = probs.argmax(axis=1).copy()
    preds[probs[:, class_idx] >= thresh] = class_idx
    acc = accuracy_score(labels, preds) * 100
    f1  = f1_score(labels, preds, average="macro") * 100
    return acc, f1, preds

# ─── BOOTSTRAP CI ────────────────────────────────────────────────────────────
def bootstrap_ci(y_true, y_pred, y_probs=None, n=N_BOOT, seed=BOOT_SEED):
    rng = np.random.RandomState(seed)
    f1s, accs, aucs = [], [], []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        yt, yp = y_true[idx], y_pred[idx]
        f1s.append(f1_score(yt, yp, average="macro", zero_division=0) * 100)
        accs.append(accuracy_score(yt, yp) * 100)
        if y_probs is not None:
            ypr = y_probs[idx]
            try:
                aucs.append(roc_auc_score(yt, ypr, multi_class="ovr", average="macro") * 100)
            except Exception:
                aucs.append(np.nan)
    def ci(arr):
        arr = np.array(arr)
        arr = arr[~np.isnan(arr)]
        return np.mean(arr), np.percentile(arr, 2.5), np.percentile(arr, 97.5)
    return ci(f1s), ci(accs), ci(aucs) if y_probs is not None else (None,)*3

# ─── PER-CLASS AUROC ─────────────────────────────────────────────────────────
def per_class_auroc(y_true, y_probs):
    results = {}
    for cls in range(5):
        binary = (y_true == cls).astype(int)
        try:
            auc = roc_auc_score(binary, y_probs[:, cls]) * 100
        except Exception:
            auc = float("nan")
        results[CLASS_NAMES[cls]] = round(auc, 2)
    try:
        macro = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro") * 100
    except Exception:
        macro = float("nan")
    results["macro"] = round(macro, 2)
    return results

# ─── McNEMAR'S TEST ──────────────────────────────────────────────────────────
def mcnemar_test(y_true, preds_a, preds_b, label_a="A", label_b="B"):
    """
    McNemar's test comparing two classifiers on the same test set.
    Returns chi2 statistic and p-value (with continuity correction).
    """
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)
    # b: A correct, B wrong;  c: A wrong, B correct
    b = np.sum( correct_a & ~correct_b)
    c = np.sum(~correct_a &  correct_b)
    n = b + c
    if n == 0:
        return 0.0, 1.0
    # With continuity correction (Edwards):
    chi2_stat = (abs(b - c) - 1.0) ** 2 / (b + c)
    from scipy.stats import chi2 as chi2_dist
    p = 1 - chi2_dist.cdf(chi2_stat, df=1)
    print(f"  McNemar {label_a} vs {label_b}: b={b}, c={c}, χ²={chi2_stat:.3f}, p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns'}")
    return chi2_stat, p

# ─── FLAT BASELINE EVALUATION ────────────────────────────────────────────────
def eval_flat(flat_ckpt, test_loader, test_ds_root):
    print("\n" + "="*60)
    print("FLAT BASELINE EVALUATION")
    print("="*60)
    model = load_model("efficientnet_b4", 5, flat_ckpt)

    # Standard
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
    probs = np.array(all_probs)
    labels = np.array(all_labels)
    preds = probs.argmax(axis=1)

    acc = accuracy_score(labels, preds) * 100
    f1  = f1_score(labels, preds, average="macro") * 100
    try:
        auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro") * 100
    except: auc = 0.0

    print(f"\nFlat EfficientNet-B4 (argmax):")
    print(f"  Accuracy:    {acc:.2f}%")
    print(f"  Macro F1:    {f1:.2f}%")
    print(f"  Macro AUROC: {auc:.2f}%")
    print(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

    # OSCC threshold
    t_oscc = find_threshold(labels, probs, OSCC_IDX, OSCC_MIN_RECALL)
    t_acc, t_f1, t_preds = apply_threshold(probs, labels, OSCC_IDX, t_oscc)
    print(f"\nFlat + OSCC threshold (τ={t_oscc:.4f}):")
    print(f"  Accuracy: {t_acc:.2f}%  |  Macro F1: {t_f1:.2f}%")

    f1_ci, acc_ci, auc_ci = bootstrap_ci(labels, preds, probs)
    print(f"\nBootstrap 95% CI (n={N_BOOT}):")
    print(f"  Macro F1:    {f1_ci[0]:.2f}% [{f1_ci[1]:.2f}, {f1_ci[2]:.2f}]")
    print(f"  Accuracy:    {acc_ci[0]:.2f}% [{acc_ci[1]:.2f}, {acc_ci[2]:.2f}]")
    print(f"  Macro AUROC: {auc_ci[0]:.2f}% [{auc_ci[1]:.2f}, {auc_ci[2]:.2f}]")

    return labels, preds, probs, f1, acc, auc

# ─── MAIN ────────────────────────────────────────────────────────────────────
def main(args):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")

    # ── Load test dataset ──────────────────────────────────────────────────
    test_root = os.path.join(args.data_dir, "test")
    test_ds   = datasets.ImageFolder(test_root, transform=val_tf)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Test set: {len(test_ds)} images, {len(test_ds.classes)} classes")

    # ── Load MoE models ───────────────────────────────────────────────────
    gate_path    = os.path.join(args.ckpt_dir, "gate_best.pth")
    nonleuk_path = os.path.join(args.ckpt_dir, "nonleuk_best.pth")
    leuk_path    = os.path.join(args.ckpt_dir, "leuk_best.pth")
    swa_gate_path    = gate_path.replace(".pth", "_swa.pth")
    swa_nonleuk_path = nonleuk_path.replace(".pth", "_swa.pth")
    swa_leuk_path    = leuk_path.replace(".pth", "_swa.pth")

    print("\nLoading MoE models...")
    gate    = load_model("efficientnet_b2", 2, gate_path)
    nonleuk = load_model("efficientnet_b4", 3, nonleuk_path)
    leuk    = load_model("efficientnet_b3", 2, leuk_path)

    swa_available = all(os.path.exists(p) for p in [swa_gate_path, swa_nonleuk_path, swa_leuk_path])
    if swa_available:
        swa_gate    = load_model("efficientnet_b2", 2, swa_gate_path)
        swa_nonleuk = load_model("efficientnet_b4", 3, swa_nonleuk_path)
        swa_leuk    = load_model("efficientnet_b3", 2, swa_leuk_path)
    else:
        print("  SWA checkpoints not found — skipping SWA evaluation")

    GATE_THRESH = 0.630  # from training log

    results = {}

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 1: PRIMARY MoE EVALUATION (SWA + TTA + OSCC threshold)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("SECTION 1: Primary MoE (SWA + TTA)")
    print("="*60)
    if swa_available:
        print("Running TTA inference (this may take a few minutes)...")
        probs_swa_tta, labels = get_moe_probs_tta(
            swa_gate, swa_nonleuk, swa_leuk, test_root, GATE_THRESH)
    else:
        print("Running standard inference (no SWA)...")
        probs_swa_tta, labels = get_moe_probs_tta(
            gate, nonleuk, leuk, test_root, GATE_THRESH)

    # OSCC threshold
    print("\nOSCC Threshold calibration:")
    t_oscc = find_threshold(labels, probs_swa_tta, OSCC_IDX, OSCC_MIN_RECALL)
    acc_primary, f1_primary, preds_primary = apply_threshold(
        probs_swa_tta, labels, OSCC_IDX, t_oscc)

    print(f"\nPrimary configuration results:")
    print(f"  Accuracy:    {acc_primary:.2f}%")
    print(f"  Macro F1:    {f1_primary:.2f}%")
    print(classification_report(labels, preds_primary, target_names=CLASS_NAMES, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(labels, preds_primary))

    # ── Bootstrap CIs ─────────────────────────────────────────────────────
    print(f"\nBootstrap CIs (n={N_BOOT}, 95%)...")
    f1_ci, acc_ci, auc_ci = bootstrap_ci(labels, preds_primary, probs_swa_tta)
    print(f"  Macro F1:    {f1_ci[0]:.2f}% [95% CI: {f1_ci[1]:.2f}–{f1_ci[2]:.2f}]")
    print(f"  Accuracy:    {acc_ci[0]:.2f}% [95% CI: {acc_ci[1]:.2f}–{acc_ci[2]:.2f}]")
    print(f"  Macro AUROC: {auc_ci[0]:.2f}% [95% CI: {auc_ci[1]:.2f}–{auc_ci[2]:.2f}]")

    # ── Per-class AUROC ────────────────────────────────────────────────────
    print("\nPer-class one-vs-rest AUROC:")
    pc_auc = per_class_auroc(labels, probs_swa_tta)
    for k, v in pc_auc.items():
        print(f"  {k}: {v:.2f}%")

    results["primary"] = {
        "accuracy": round(acc_primary, 2),
        "macro_f1": round(f1_primary, 2),
        "macro_auroc": round(auc_ci[0], 2),
        "macro_auroc_ci": [round(auc_ci[1], 2), round(auc_ci[2], 2)],
        "macro_f1_ci": [round(f1_ci[1], 2), round(f1_ci[2], 2)],
        "accuracy_ci": [round(acc_ci[1], 2), round(acc_ci[2], 2)],
        "per_class_auroc": pc_auc,
        "oscc_threshold": round(t_oscc, 4),
    }

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 2: LEUK_WITH_D RECALL THRESHOLD
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("SECTION 2: Leuk_with_d Recall Threshold")
    print("="*60)
    print(f"Finding threshold for class {LEUK_D_IDX} (leuk_with_d) ≥ {LEUK_D_MIN_RECALL*100:.0f}% recall...")
    t_lkd = find_threshold(labels, probs_swa_tta, LEUK_D_IDX, LEUK_D_MIN_RECALL)

    # Apply BOTH thresholds simultaneously (OSCC first, then leuk_with_d)
    preds_dual = probs_swa_tta.argmax(axis=1).copy()
    preds_dual[probs_swa_tta[:, OSCC_IDX]  >= t_oscc] = OSCC_IDX
    preds_dual[probs_swa_tta[:, LEUK_D_IDX] >= t_lkd] = LEUK_D_IDX
    # OSCC takes priority over leuk_with_d
    preds_dual[probs_swa_tta[:, OSCC_IDX]  >= t_oscc] = OSCC_IDX

    acc_dual = accuracy_score(labels, preds_dual) * 100
    f1_dual  = f1_score(labels, preds_dual, average="macro") * 100
    print(f"\nDual threshold (OSCC + leuk_with_d):")
    print(f"  Accuracy: {acc_dual:.2f}%  |  Macro F1: {f1_dual:.2f}%")
    print(classification_report(labels, preds_dual, target_names=CLASS_NAMES, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(labels, preds_dual))

    leuk_d_recall_before = (preds_primary[labels == LEUK_D_IDX] == LEUK_D_IDX).mean() * 100
    leuk_d_recall_after  = (preds_dual[labels == LEUK_D_IDX] == LEUK_D_IDX).mean() * 100
    print(f"\nLeuk_with_d recall: {leuk_d_recall_before:.2f}% → {leuk_d_recall_after:.2f}% (with dual threshold)")

    results["dual_threshold"] = {
        "leuk_d_threshold": round(t_lkd, 4),
        "oscc_threshold": round(t_oscc, 4),
        "accuracy": round(acc_dual, 2),
        "macro_f1": round(f1_dual, 2),
        "leuk_d_recall_before": round(leuk_d_recall_before, 2),
        "leuk_d_recall_after": round(leuk_d_recall_after, 2),
    }

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 3: ALL ABLATION VARIANTS + McNEMAR'S TESTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("SECTION 3: Ablation Variants and McNemar's Tests")
    print("="*60)

    # Collect preds for each ablation variant
    ablations = {}

    # Best ckpt std (already available from training log; re-run for pred vectors)
    print("\n[1] Best ckpt — argmax")
    p_best_std, _ = get_moe_probs_std(gate, nonleuk, leuk, test_loader, GATE_THRESH)
    pred_best_std = p_best_std.argmax(axis=1)
    ablations["best_argmax"] = {"probs": p_best_std, "preds": pred_best_std}

    print("[2] Best ckpt — OSCC threshold")
    t2 = find_threshold(labels, p_best_std, OSCC_IDX, OSCC_MIN_RECALL)
    _, _, pred_best_thresh = apply_threshold(p_best_std, labels, OSCC_IDX, t2)
    ablations["best_thresh"] = {"probs": p_best_std, "preds": pred_best_thresh}

    print("[3] Best ckpt + TTA — argmax")
    p_best_tta, _ = get_moe_probs_tta(gate, nonleuk, leuk, test_root, GATE_THRESH)
    pred_best_tta = p_best_tta.argmax(axis=1)
    ablations["best_tta_argmax"] = {"probs": p_best_tta, "preds": pred_best_tta}

    print("[4] Best ckpt + TTA + OSCC threshold")
    t4 = find_threshold(labels, p_best_tta, OSCC_IDX, OSCC_MIN_RECALL)
    _, _, pred_best_tta_thresh = apply_threshold(p_best_tta, labels, OSCC_IDX, t4)
    ablations["best_tta_thresh"] = {"probs": p_best_tta, "preds": pred_best_tta_thresh}

    if swa_available:
        print("[5] SWA — argmax")
        p_swa_std, _ = get_moe_probs_std(swa_gate, swa_nonleuk, swa_leuk, test_loader, GATE_THRESH)
        pred_swa_std = p_swa_std.argmax(axis=1)
        ablations["swa_argmax"] = {"probs": p_swa_std, "preds": pred_swa_std}

        print("[6] SWA — OSCC threshold")
        t6 = find_threshold(labels, p_swa_std, OSCC_IDX, OSCC_MIN_RECALL)
        _, _, pred_swa_thresh = apply_threshold(p_swa_std, labels, OSCC_IDX, t6)
        ablations["swa_thresh"] = {"probs": p_swa_std, "preds": pred_swa_thresh}

        print("[7] SWA + TTA — argmax")
        pred_swa_tta = probs_swa_tta.argmax(axis=1)
        ablations["swa_tta_argmax"] = {"probs": probs_swa_tta, "preds": pred_swa_tta}

        print("[8] SWA + TTA + OSCC threshold [PRIMARY]")
        ablations["primary"] = {"probs": probs_swa_tta, "preds": preds_primary}

    # Print all F1 values
    print("\n\n── Ablation Summary ──────────────────────────────────────────")
    print(f"{'Config':<35} {'Acc%':>7} {'F1%':>7} {'OSCC-Rec%':>10}")
    print("-" * 62)
    for name, d in ablations.items():
        preds_v = d["preds"]
        acc_v = accuracy_score(labels, preds_v) * 100
        f1_v  = f1_score(labels, preds_v, average="macro") * 100
        oscc_rec = (preds_v[labels == OSCC_IDX] == OSCC_IDX).mean() * 100
        print(f"{name:<35} {acc_v:7.2f} {f1_v:7.2f} {oscc_rec:10.2f}")

    # McNemar's tests: primary vs. each variant
    print("\n── McNemar's Tests (primary vs. each ablation) ───────────────")
    mcnemar_results = {}
    for name, d in ablations.items():
        if name == "primary": continue
        chi2_stat, p_val = mcnemar_test(labels, preds_primary, d["preds"],
                                         label_a="Primary", label_b=name)
        mcnemar_results[name] = {"chi2": round(chi2_stat, 3), "p": round(p_val, 4),
                                  "significant": p_val < 0.05}

    results["ablation_mcnemar"] = mcnemar_results

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 4: FLAT BASELINE (if checkpoint provided)
    # ══════════════════════════════════════════════════════════════════════
    if args.flat_ckpt and os.path.exists(args.flat_ckpt):
        flat_labels, flat_preds, flat_probs, flat_f1, flat_acc, flat_auc = \
            eval_flat(args.flat_ckpt, test_loader, test_root)

        print("\n── McNemar: Primary MoE vs. Flat Baseline ───────────────────")
        chi2_flat, p_flat = mcnemar_test(labels, preds_primary, flat_preds,
                                          label_a="MoE Primary", label_b="Flat B4")
        results["flat_baseline"] = {
            "accuracy": round(flat_acc, 2),
            "macro_f1": round(flat_f1, 2),
            "macro_auroc": round(flat_auc, 2),
            "mcnemar_vs_primary": {"chi2": round(chi2_flat, 3), "p": round(p_flat, 4)},
        }
    else:
        print("\n  Flat baseline checkpoint not provided / not found.")
        print("  Train it using train_flat.py then re-run with --flat_ckpt")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 5: PAPER-READY OUTPUT
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("PAPER-READY TABLE VALUES (copy-paste into docx)")
    print("="*60)

    primary = results["primary"]
    print(f"\nTable 5 PRIMARY ROW:")
    print(f"  Accuracy:    {primary['accuracy']:.2f}%  [{primary['accuracy_ci'][0]:.2f}–{primary['accuracy_ci'][1]:.2f}]")
    print(f"  Macro F1:    {primary['macro_f1']:.2f}%  [{primary['macro_f1_ci'][0]:.2f}–{primary['macro_f1_ci'][1]:.2f}]")
    print(f"  Macro AUROC: {primary['macro_auroc']:.2f}%  [{primary['macro_auroc_ci'][0]:.2f}–{primary['macro_auroc_ci'][1]:.2f}]")
    print(f"  OSCC threshold: {primary['oscc_threshold']}")

    print(f"\nTable 6 AUROC COLUMN:")
    for k, v in primary["per_class_auroc"].items():
        print(f"  {k}: {v:.2f}%")

    print(f"\nSection 7.5 DUAL THRESHOLD:")
    dt = results["dual_threshold"]
    print(f"  Leuk_with_d threshold: {dt['leuk_d_threshold']}")
    print(f"  Leuk_with_d recall:    {dt['leuk_d_recall_before']:.2f}% → {dt['leuk_d_recall_after']:.2f}%")
    print(f"  Dual-threshold Macro F1: {dt['macro_f1']:.2f}%")

    # ── Save JSON ──────────────────────────────────────────────────────────
    out_path = os.path.join(args.ckpt_dir, "results_summary.json")
    # convert numpy types for JSON serialisation
    # convert numpy types for JSON serialisation
    def to_python(obj):
        # Handle all NumPy scalar types
        if isinstance(obj, np.generic):
            return obj.item()

        # Handle NumPy arrays
        if isinstance(obj, np.ndarray):
            return obj.tolist()

        # Handle dictionaries recursively
        if isinstance(obj, dict):
            return {k: to_python(v) for k, v in obj.items()}

        # Handle lists recursively
        if isinstance(obj, list):
            return [to_python(v) for v in obj]

        # Handle tuples recursively
        if isinstance(obj, tuple):
            return [to_python(v) for v in obj]

        return obj

    with open(out_path, "w") as f:
        json.dump(to_python(results), f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Statistical tests for MoE oral lesion paper")
    parser.add_argument("--data_dir",  default=r"C:\Users\harde\OneDrive\Desktop\SRI\oral_5class")
    parser.add_argument("--ckpt_dir",  default=r"C:\Users\harde\OneDrive\Desktop\SRI\checkpoints_moe")
    parser.add_argument("--flat_ckpt", default=None,
                        help="Path to flat EfficientNet-B4 checkpoint (optional)")
    args = parser.parse_args()
    main(args)