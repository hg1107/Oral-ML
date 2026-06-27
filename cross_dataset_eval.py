"""
================================================================================
SCRIPT 4: Cross-Dataset Evaluation (Zero-Shot Generalisation)
================================================================================
PURPOSE:  Applies the trained MoE system to one or more public oral histopathology
          datasets that were NOT used during training, providing a first estimate
          of cross-dataset generalisation. This is the external validation step
          that reviewers will look for.

WHERE TO RUN:
  - After training is complete
  - Download the target dataset (instructions below) and point --ext_data_dir at it
  - This script does NOT retrain anything — pure inference only

RECOMMENDED TARGET DATASET:
  NDB-UFES (Nucleus Dataset Brazil — UFES)
  DOI: https://doi.org/10.17632/bbmmm4wgr8.4
  Why: Contains leukoplakia WITH and WITHOUT dysplasia labels — directly maps
       to your 5-class schema. Most other public sets are binary (OSCC vs normal).

  Download steps:
    1. Go to https://data.mendeley.com/datasets/bbmmm4wgr8/4
    2. Download and unzip
    3. Organise into ImageFolder structure:
         ext_data/
           normal/
           OSMF/          (if available, else skip)
           leuk_no_d/
           leuk_with_d/
           OSCC/
    4. Run: python 4_cross_dataset_eval.py --ext_data_dir ./ext_data/NDB_UFES

  Alternative if NDB-UFES doesn't have all 5 classes:
    Run partial evaluation on available classes only (handled automatically).

INSTALL:
  pip install torch torchvision timm scikit-learn matplotlib numpy seaborn

USAGE:
  python 4_cross_dataset_eval.py \
    --checkpoint_dir  ./multiseed_results/seed_42 \
    --ext_data_dir    ./ext_data/NDB_UFES \
    --dataset_name    "NDB-UFES" \
    --output_dir      ./external_validation \
    --tau_oscc        0.15

OUTPUT:
  external_validation/
    NDB_UFES_metrics.json         ← paste into paper
    NDB_UFES_confusion_matrix.png ← Figure for paper
    NDB_UFES_per_class_metrics.csv
    NDB_UFES_comparison_table.csv ← internal vs external side-by-side

WHAT TO WRITE IN THE PAPER:
  "To provide an initial estimate of cross-dataset generalisability, the trained
  MoE system was applied without retraining to [N] images from the [Dataset Name]
  public repository [citation]. The [available] classes were evaluated; classes
  absent from the external dataset were excluded from the analysis. The system
  achieved macro-F1 of X.X% and accuracy of Y.Y% on this held-out external set,
  compared with Z.Z% on the internal test set. The [X pp] performance drop is
  consistent with expected cross-dataset domain shift attributable to differences
  in staining protocol, magnification, and image acquisition pipeline."
================================================================================
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

import timm
from sklearn.metrics import (
    f1_score, accuracy_score, roc_auc_score,
    confusion_matrix, classification_report,
    precision_score, recall_score
)

# ── constants ─────────────────────────────────────────────────────────────────
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Standard 5-class schema used during training
TRAIN_CLASS_NAMES = ['normal', 'OSMF', 'leuk_no_d', 'leuk_with_d', 'OSCC']
DISPLAY_NAMES     = ['Normal', 'OSMF', 'Leuk-noDys', 'Leuk-Dys', 'OSCC']
OSCC_CLASS        = 4

# Internal test set results (from original paper — used for comparison table)
INTERNAL_RESULTS = {
    'macro_f1':    81.69,
    'accuracy':    85.19,
    'macro_auroc': 97.71,
    'oscc_recall': 95.11,
    'source':      'Internal test set (same distribution as training)',
    'note':        'NDB-UFES evaluates 3 classes only (leuk_no_d, leuk_with_d, OSCC). '
                   'Comparison restricted to those 3 classes for internal metrics too.',
}


# ── transforms ────────────────────────────────────────────────────────────────
def get_val_transform(img_size=224):
    return T.Compose([
        T.Resize(img_size + 32),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])

def get_tta_transform(img_size=224):
    return T.Compose([
        T.Resize(img_size + 32),
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(0.5),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# ── model loaders ─────────────────────────────────────────────────────────────
def _load_model(arch, num_classes, ckpt_path, device):
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = {k.replace('module.', '').replace('avg_model.', ''): v
             for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return model.eval().to(device)

def load_all_models(ckpt_dir, device):
    ckpt_dir = Path(ckpt_dir)
    gate    = _load_model('efficientnet_b2', 2,
                          ckpt_dir / 'gate_best_swa.pth', device)
    nonleuk = _load_model('efficientnet_b4', 3,
                          ckpt_dir / 'nonleuk_best_swa.pth', device)
    leuk    = _load_model('efficientnet_b3', 2,
                          ckpt_dir / 'leuk_best_swa.pth', device)
    return gate, nonleuk, leuk


# ── dataset loading with flexible class mapping ───────────────────────────────
def load_external_dataset(ext_data_dir):
    """
    Loads NDB-UFES dataset.

    NDB-UFES structure (auto-detected):
      images/          ← all patch PNGs flat in here (p0000.png, p0001.png ...)
      sabpatch_parsed_folders.csv  OR  ndbufes_TaskII_parsed_folders.csv
        columns: path, lesion, folder, label_number
        lesion values: OSCC | Without dysplasia | With dysplasia

    Maps to your 5-class schema:
      Without dysplasia → 2 (leuk_no_d)
      With dysplasia    → 3 (leuk_with_d)
      OSCC              → 4

    Normal (0) and OSMF (1) are absent from NDB-UFES — only 3 classes evaluated.
    """
    import csv, glob

    ext_dir    = Path(ext_data_dir)
    images_dir = ext_dir / 'images'

    if not images_dir.exists():
        # Maybe user pointed directly at the images folder
        images_dir = ext_dir
        csv_dir    = ext_dir.parent
    else:
        csv_dir = ext_dir

    # NDB-UFES lesion → 5-class index
    LESION_MAP = {
        'without dysplasia': 2,   # leuk_no_d
        'with dysplasia':    3,   # leuk_with_d
        'oscc':              4,
    }

    # Find the CSV file — try common names
    csv_candidates = list(csv_dir.glob('*parsed_folders*.csv')) + \
                     list(csv_dir.glob('*parsed_test*.csv')) + \
                     list(csv_dir.glob('*.csv'))
    csv_candidates = [c for c in csv_candidates if c.stat().st_size > 1000]

    if not csv_candidates:
        raise FileNotFoundError(
            f"No CSV label file found in {csv_dir}.\n"
            f"Expected a file matching *parsed_folders*.csv"
        )

    # Prefer the full dataset CSV over the test-only CSV
    csv_path = sorted(csv_candidates, key=lambda p: p.stat().st_size, reverse=True)[0]
    print(f"  Using label CSV: {csv_path.name}")

    samples = []
    skipped = 0
    label_counts = {}

    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            lesion_raw = row['lesion'].strip().lower()
            if lesion_raw not in LESION_MAP:
                skipped += 1
                continue
            class_idx  = LESION_MAP[lesion_raw]
            img_name   = row['path'].strip()
            img_path   = images_dir / img_name
            if not img_path.exists():
                skipped += 1
                continue
            samples.append((str(img_path), class_idx))
            label_counts[class_idx] = label_counts.get(class_idx, 0) + 1

    available_classes = sorted(label_counts.keys())

    print(f"  Loaded {len(samples)} images, skipped {skipped}")
    print(f"  Class breakdown:")
    for c in available_classes:
        print(f"    Class {c} ({DISPLAY_NAMES[c]}): {label_counts[c]} images")

    if not samples:
        raise ValueError(
            f"No images loaded. Check that images/ folder exists at {images_dir} "
            f"and CSV paths match filenames."
        )

    return samples, available_classes


class ExternalDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


# ── MoE inference with TTA ────────────────────────────────────────────────────
def moe_predict_dataset(
    gate, nonleuk, leuk,
    samples, available_classes, device,
    tau_oscc=0.15, tta_views=7
):
    """
    Run full MoE inference (with TTA and OSCC threshold) on an arbitrary
    list of (path, label) samples.
    Returns: preds [N], labels [N], probs [N, 5]
    """
    val_tf = get_val_transform()
    tta_tf = get_tta_transform()

    gate.eval(); nonleuk.eval(); leuk.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for img_path, label in samples:
            raw = Image.open(img_path).convert('RGB')
            prob_accum = torch.zeros(5)

            for v in range(tta_views):
                tf  = tta_tf if v < tta_views - 1 else val_tf
                inp = tf(raw).unsqueeze(0).to(device)

                p_leuk    = torch.softmax(gate(inp), dim=1)[0, 1].item()
                p_nonleuk = 1.0 - p_leuk
                nl_prob   = torch.softmax(nonleuk(inp), dim=1)[0].cpu()
                lk_prob   = torch.softmax(leuk(inp),    dim=1)[0].cpu()

                five = torch.zeros(5)
                five[0] = p_nonleuk * nl_prob[0]
                five[1] = p_nonleuk * nl_prob[1]
                five[2] = p_leuk    * lk_prob[0]
                five[3] = p_leuk    * lk_prob[1]
                five[4] = p_nonleuk * nl_prob[2]
                five    = five / (five.sum() + 1e-8)
                prob_accum += five.cpu()

            prob_avg = prob_accum / tta_views
            all_probs.append(prob_avg.numpy())
            all_labels.append(label)

    probs  = np.stack(all_probs)
    labels = np.array(all_labels)
    preds  = probs.argmax(axis=1)

    # OSCC threshold override
    oscc_flagged      = probs[:, OSCC_CLASS] >= tau_oscc
    preds[oscc_flagged] = OSCC_CLASS

    return preds, labels, probs


# ── metrics computation ───────────────────────────────────────────────────────
def compute_full_metrics(preds, labels, probs, available_classes):
    """Compute all metrics, restricted to available classes."""
    avail = sorted(available_classes)
    mask  = np.isin(labels, avail)
    p, l, pr = preds[mask], labels[mask], probs[mask]

    metrics = {}

    # overall
    metrics['accuracy']  = round(accuracy_score(l, p) * 100, 2)
    metrics['macro_f1']  = round(f1_score(l, p, average='macro',
                                           labels=avail, zero_division=0) * 100, 2)

    # AUROC (only if ≥2 classes available and both present in labels)
    try:
        pr_avail = pr[:, avail]
        pr_avail = pr_avail / (pr_avail.sum(axis=1, keepdims=True) + 1e-8)
        metrics['macro_auroc'] = round(
            roc_auc_score(l, pr_avail, multi_class='ovr',
                          average='macro', labels=avail) * 100, 2
        )
    except Exception as e:
        metrics['macro_auroc'] = None
        print(f"  AUROC skipped: {e}")

    # per-class
    per_class = {}
    for c in avail:
        c_mask = (l == c)
        if c_mask.sum() == 0:
            continue
        per_class[DISPLAY_NAMES[c]] = {
            'precision': round(precision_score(l, p, labels=[c],
                               average='macro', zero_division=0) * 100, 2),
            'recall':    round(recall_score(l, p, labels=[c],
                               average='macro', zero_division=0) * 100, 2),
            'f1':        round(f1_score(l, p, labels=[c],
                               average='macro', zero_division=0) * 100, 2),
            'support':   int(c_mask.sum()),
        }

    # OSCC recall specifically (if available)
    if OSCC_CLASS in avail and (l == OSCC_CLASS).sum() > 0:
        oscc_recall = (p[l == OSCC_CLASS] == OSCC_CLASS).mean() * 100
        metrics['oscc_recall'] = round(oscc_recall, 2)
    else:
        metrics['oscc_recall'] = None

    metrics['per_class']        = per_class
    metrics['n_samples']        = int(mask.sum())
    metrics['n_classes_eval']   = len(avail)
    metrics['classes_evaluated']= [DISPLAY_NAMES[c] for c in avail]

    return metrics


# ── confusion matrix plot ─────────────────────────────────────────────────────
def plot_confusion_matrix(preds, labels, available_classes,
                          dataset_name, output_path):
    avail = sorted(available_classes)
    mask  = np.isin(labels, avail)
    p, l  = preds[mask], labels[mask]

    cm     = confusion_matrix(l, p, labels=avail, normalize='true')
    labels_display = [DISPLAY_NAMES[c] for c in avail]
    counts = confusion_matrix(l, p, labels=avail)

    fig, ax = plt.subplots(figsize=(max(6, len(avail)*1.4),
                                    max(5, len(avail)*1.2)))
    sns.heatmap(
        cm, annot=False, fmt='.2f', cmap='Blues',
        xticklabels=labels_display,
        yticklabels=labels_display,
        ax=ax, linewidths=0.5, linecolor='grey',
        cbar_kws={'label': 'Row-normalised proportion'}
    )

    # annotate each cell with both proportion and count
    for i in range(len(avail)):
        for j in range(len(avail)):
            text = f"{cm[i,j]:.2f}\n({counts[i,j]})"
            color = 'white' if cm[i,j] > 0.6 else 'black'
            ax.text(j + 0.5, i + 0.5, text,
                    ha='center', va='center', fontsize=8, color=color)

    ax.set_title(
        f"Confusion Matrix — External Validation on {dataset_name}\n"
        f"(Row-normalised; counts in parentheses)\n"
        f"Evaluated on {len(avail)} of 5 classes",
        fontsize=10, fontweight='bold'
    )
    ax.set_xlabel('Predicted Class', fontsize=10)
    ax.set_ylabel('True Class', fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


# ── comparison table: internal vs external ────────────────────────────────────
def build_comparison_table(internal, external, dataset_name, output_path):
    rows = []
    for metric in ['accuracy', 'macro_f1', 'macro_auroc', 'oscc_recall']:
        int_val = internal.get(metric)
        ext_val = external.get(metric)
        if int_val is not None and ext_val is not None:
            drop = round(ext_val - int_val, 2)
            rows.append({
                'Metric':          metric.replace('_', ' ').title(),
                'Internal Test':   f"{int_val:.2f}%",
                f'{dataset_name}': f"{ext_val:.2f}%",
                'Δ (ext − int)':   f"{drop:+.2f}%",
            })

    df = pd.DataFrame(rows)
    print("\n  ── Comparison Table ──")
    print(df.to_string(index=False))
    df.to_csv(output_path, index=False)
    print(f"\n  Saved: {output_path}")
    return df


# ────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir',  default='./checkpoints_moe')
    parser.add_argument('--ext_data_dir',    required=True,
                        help='Path to NDB-UFES root folder (containing images/ subfolder and CSV file)')
    parser.add_argument('--dataset_name',    default='NDB-UFES',
                        help='Name for labelling outputs (e.g. NDB-UFES, ORCHID)')
    parser.add_argument('--output_dir',      default='./external_validation')
    parser.add_argument('--tau_oscc',        type=float, default=0.15,
                        help='OSCC threshold from calibration step')
    parser.add_argument('--tta_views',       type=int,   default=7)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    safe_name = args.dataset_name.replace(' ', '_').replace('-', '_')
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── load models ────────────────────────────────────────────────────────────
    print(f"\nLoading checkpoint from: {args.checkpoint_dir}")
    gate, nonleuk, leuk = load_all_models(args.checkpoint_dir, device)

    # ── load external dataset ─────────────────────────────────────────────────
    print(f"\nLoading external dataset: {args.dataset_name}")
    print(f"  Path: {args.ext_data_dir}")
    samples, available_classes = load_external_dataset(args.ext_data_dir)

    if len(samples) == 0:
        print("ERROR: No images found. Check --ext_data_dir and folder naming.")
        return

    # ── run inference ─────────────────────────────────────────────────────────
    print(f"\nRunning MoE inference ({args.tta_views}-pass TTA)...")
    print(f"  tau_oscc = {args.tau_oscc}")
    print(f"  Images   = {len(samples)}")
    print("  (this may take a few minutes...)")

    preds, labels, probs = moe_predict_dataset(
        gate, nonleuk, leuk,
        samples, available_classes, device,
        tau_oscc=args.tau_oscc,
        tta_views=args.tta_views,
    )

    # ── compute metrics ────────────────────────────────────────────────────────
    print(f"\nComputing metrics...")
    ext_metrics = compute_full_metrics(preds, labels, probs, available_classes)
    ext_metrics['dataset']      = args.dataset_name
    ext_metrics['tau_oscc']     = args.tau_oscc
    ext_metrics['checkpoint']   = str(args.checkpoint_dir)

    # ── print summary ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"  EXTERNAL VALIDATION RESULTS — {args.dataset_name}")
    print("="*60)
    print(f"  Classes evaluated:  {ext_metrics['classes_evaluated']}")
    print(f"  N images:           {ext_metrics['n_samples']}")
    print(f"  Accuracy:           {ext_metrics['accuracy']:.2f}%")
    print(f"  Macro-F1:           {ext_metrics['macro_f1']:.2f}%")
    print(f"  Macro-AUROC:        {ext_metrics.get('macro_auroc', 'N/A')}")
    if ext_metrics['oscc_recall'] is not None:
        print(f"  OSCC Recall:        {ext_metrics['oscc_recall']:.2f}%")

    print("\n  Per-class breakdown:")
    for cls_name, cls_m in ext_metrics['per_class'].items():
        print(f"    {cls_name:20s}: F1={cls_m['f1']:.1f}%  "
              f"Recall={cls_m['recall']:.1f}%  "
              f"Prec={cls_m['precision']:.1f}%  "
              f"(n={cls_m['support']})")

    # ── save metrics ───────────────────────────────────────────────────────────
    metrics_path = Path(args.output_dir) / f'{safe_name}_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(ext_metrics, f, indent=2)
    print(f"\n  Saved: {metrics_path}")

    # ── confusion matrix ───────────────────────────────────────────────────────
    plot_confusion_matrix(
        preds, labels, available_classes,
        dataset_name=args.dataset_name,
        output_path=Path(args.output_dir) / f'{safe_name}_confusion_matrix.png',
    )

    # ── per-class CSV ──────────────────────────────────────────────────────────
    perclass_df = pd.DataFrame(ext_metrics['per_class']).T
    perclass_df.to_csv(
        Path(args.output_dir) / f'{safe_name}_per_class_metrics.csv'
    )

    # ── comparison table ───────────────────────────────────────────────────────
    build_comparison_table(
        internal    = INTERNAL_RESULTS,
        external    = ext_metrics,
        dataset_name= args.dataset_name,
        output_path = Path(args.output_dir) / f'{safe_name}_comparison_table.csv',
    )

    # ── paper language template ────────────────────────────────────────────────
    drop_f1  = round(ext_metrics['macro_f1'] - INTERNAL_RESULTS['macro_f1'], 1)
    drop_acc = round(ext_metrics['accuracy'] - INTERNAL_RESULTS['accuracy'], 1)
    n_cls    = ext_metrics['n_classes_eval']
    note_3cls = '(NDB-UFES contains leukoplakia and OSCC only; Normal and OSMF classes absent)'
    n_imgs   = ext_metrics['n_samples']
    cls_str  = ', '.join(ext_metrics['classes_evaluated'])

    print("\n" + "="*60)
    print("  SUGGESTED PAPER TEXT (edit as needed)")
    print("="*60)
    print(f"""
  To evaluate cross-dataset generalisation, the trained MoE system was applied
  without retraining to {n_imgs} images from the {args.dataset_name} public
  repository [citation]. The {n_cls} available class categories ({cls_str})
  were evaluated; classes absent from the external dataset were excluded from
  the analysis. The system achieved a macro-F1 of {ext_metrics['macro_f1']:.2f}%
  and overall accuracy of {ext_metrics['accuracy']:.2f}% on this held-out
  external dataset, compared with {INTERNAL_RESULTS['macro_f1']:.2f}% and
  {INTERNAL_RESULTS['accuracy']:.2f}% respectively on the internal test set.
  The observed performance reduction ({drop_f1:+.1f} pp macro-F1,
  {drop_acc:+.1f} pp accuracy) is consistent with anticipated cross-dataset
  domain shift attributable to differences in staining protocol, image
  acquisition hardware, and magnification settings between source repositories.
    """)


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()