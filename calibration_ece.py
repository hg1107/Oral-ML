"""
================================================================================
SCRIPT 3: Calibration Analysis — ECE + Reliability Diagrams
================================================================================
PURPOSE:  Computes Expected Calibration Error (ECE) for each specialist network
          and for the assembled MoE system, then generates publication-ready
          reliability (calibration) diagrams. Also applies temperature scaling
          if ECE > 5% and reports the improvement.

WHERE TO RUN:
  - After training is complete and checkpoints are saved
  - Needs the validation set for temperature scaling calibration
  - Needs the test set for final ECE and reliability diagram reporting

INSTALL:
  pip install torch torchvision timm scikit-learn matplotlib numpy netcal

  # netcal is optional but provides multi-class ECE:
  pip install netcal

USAGE:
  python 3_calibration_ece.py \
    --data_dir       ./data \
    --checkpoint_dir ./multiseed_results/seed_42 \
    --output_dir     ./calibration_results

OUTPUT:
  calibration_results/
    reliability_diagram_nonleuk.png     ← Figure for paper
    reliability_diagram_leuk.png
    reliability_diagram_moe_system.png  ← Full 5-class MoE
    ece_results.json                    ← ECE values, paste into paper
    temperature_values.json             ← Learned temperature per network
================================================================================
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import timm
from sklearn.metrics import accuracy_score
from sklearn.calibration import calibration_curve

# ── constants ─────────────────────────────────────────────────────────────────
MEAN          = [0.485, 0.456, 0.406]
STD           = [0.229, 0.224, 0.225]
CLASS_NAMES_5 = ['Normal', 'OSMF', 'Leuk-noDys', 'Leuk-Dys', 'OSCC']
OSCC_CLASS    = 4


# ── transforms ────────────────────────────────────────────────────────────────
def get_val_transform():
    return T.Compose([
        T.Resize(224),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# ── model loaders ─────────────────────────────────────────────────────────────
def _load_model(arch, num_classes, ckpt_path, device):
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    # strip AveragedModel prefix if present
    state = {k.replace('module.', '').replace('avg_model.', ''): v
             for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return model.eval().to(device)

def load_all_models(ckpt_dir, device):
    ckpt_dir = Path(ckpt_dir)
    gate     = _load_model('efficientnet_b2', 2,
                           ckpt_dir / 'gate_best_swa.pth', device)
    nonleuk  = _load_model('efficientnet_b4', 3,
                           ckpt_dir / 'nonleuk_best_swa.pth', device)
    leuk     = _load_model('efficientnet_b3', 2,
                           ckpt_dir / 'leuk_best_swa.pth', device)
    return gate, nonleuk, leuk


# ── temperature scaling wrapper ───────────────────────────────────────────────
class TemperatureScaledModel(nn.Module):
    """
    Guo et al. (2017) temperature scaling: single scalar T divides logits.
    T > 1 → softer (less confident), T < 1 → sharper (more confident).
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1))   # start at T=1

    def forward(self, x):
        with torch.no_grad():
            logits = self.model(x)
        return logits / self.temperature

    def fit(self, val_loader, device, lr=0.01, max_iter=200):
        """Optimise temperature on the validation set (NLL loss)."""
        self.to(device)
        nll = nn.CrossEntropyLoss()
        optimiser = torch.optim.LBFGS(
            [self.temperature], lr=lr, max_iter=max_iter
        )

        logits_all, labels_all = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                logits_all.append(self.model(imgs.to(device)).cpu())
                labels_all.append(labels)
        logits_all = torch.cat(logits_all)
        labels_all = torch.cat(labels_all)

        def closure():
            optimiser.zero_grad()
            scaled = logits_all.to(device) / self.temperature
            loss = nll(scaled, labels_all.to(device))
            loss.backward()
            return loss

        optimiser.step(closure)
        print(f"    Temperature learned: T = {self.temperature.item():.4f}")
        return self.temperature.item()


# ── inference helpers ─────────────────────────────────────────────────────────
@torch.no_grad()
def get_logits_and_labels(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for imgs, labels in loader:
        all_logits.append(model(imgs.to(device)).cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


class FilteredSubset(torch.utils.data.Dataset):
    """Module-level class — required for Windows multiprocessing compatibility."""
    def __init__(self, samples, transform, remap):
        self.samples   = samples
        self.transform = transform
        self.remap     = remap

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, l = self.samples[i]
        img = Image.open(p).convert('RGB')
        return self.transform(img), self.remap[l]


def build_filtered_loader(dataset_root, keep_classes, remap, batch_size=64):
    """Loader for a subset of classes, remapping labels."""
    ds      = ImageFolder(dataset_root, transform=get_val_transform())
    samples = [(p, l) for p, l in ds.samples if l in keep_classes]
    subset  = FilteredSubset(samples, ds.transform, remap)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)


# ── ECE computation ───────────────────────────────────────────────────────────
def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Multi-class ECE using the confidence-of-prediction formulation:
      ECE = Σ_{bin} (|bin| / N) * |acc(bin) - conf(bin)|
    where confidence = max probability across classes.
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct     = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n   = len(labels)

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc  = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)

    return float(ece * 100)   # return as percentage


def compute_perclass_ece(probs: np.ndarray, labels: np.ndarray,
                         class_names, n_bins: int = 10) -> dict:
    """One-vs-rest ECE per class."""
    results = {}
    n = len(labels)
    for c, name in enumerate(class_names):
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        class_probs = probs[:, c]
        class_true  = (labels == c).astype(float)
        ece = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (class_probs > lo) & (class_probs <= hi)
            if mask.sum() == 0:
                continue
            acc  = class_true[mask].mean()
            conf = class_probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
        results[name] = round(float(ece * 100), 2)
    return results


# ── reliability diagram ───────────────────────────────────────────────────────
def plot_reliability_diagram(
    probs_before, probs_after, labels,
    title, output_path,
    class_names=None, n_bins=10
):
    """
    Two-panel figure:
      Left:  reliability diagram (confidence vs accuracy) before temp scaling
      Right: reliability diagram after temp scaling
    Bar chart shows fraction of samples per confidence bin.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=12, fontweight='bold')

    for ax, probs, label in zip(
        axes,
        [probs_before, probs_after],
        ['Before Temperature Scaling', 'After Temperature Scaling']
    ):
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        correct     = (predictions == labels).astype(float)

        bin_edges  = np.linspace(0.0, 1.0, n_bins + 1)
        bin_acc    = []
        bin_conf   = []
        bin_frac   = []
        bin_centres= []

        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (confidences > lo) & (confidences <= hi)
            bin_centres.append((lo + hi) / 2)
            if mask.sum() == 0:
                bin_acc.append(0.0)
                bin_conf.append((lo + hi) / 2)
                bin_frac.append(0.0)
            else:
                bin_acc.append(correct[mask].mean())
                bin_conf.append(confidences[mask].mean())
                bin_frac.append(mask.mean())

        bin_centres = np.array(bin_centres)
        bin_acc     = np.array(bin_acc)
        bin_conf    = np.array(bin_conf)
        bin_frac    = np.array(bin_frac)

        width = 1.0 / n_bins

        # bar: accuracy per bin
        bars = ax.bar(bin_centres, bin_acc, width=width * 0.85,
                      alpha=0.7, color='steelblue', label='Accuracy per bin',
                      edgecolor='white', linewidth=0.5)

        # diagonal = perfect calibration
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, label='Perfect calibration')

        # gap shading: overconfident regions (red), underconfident (blue)
        for bc, ba, bf in zip(bin_centres, bin_acc, bin_frac):
            if bf > 0:
                color = 'salmon' if bc > ba else 'lightblue'
                ax.fill_between([bc - width/2, bc + width/2],
                                [ba, ba], [bc, bc],
                                alpha=0.4, color=color)

        ece = compute_ece(probs, labels, n_bins=15)
        acc = accuracy_score(labels, predictions) * 100

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Confidence (max predicted probability)', fontsize=10)
        ax.set_ylabel('Accuracy', fontsize=10)
        ax.set_title(f"{label}\nECE = {ece:.2f}%  |  Accuracy = {acc:.1f}%",
                     fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(alpha=0.3)

        # secondary axis: fraction of samples (histogram)
        ax2 = ax.twinx()
        ax2.bar(bin_centres, bin_frac, width=width * 0.85,
                alpha=0.2, color='orange', label='Fraction of samples')
        ax2.set_ylabel('Fraction of samples', fontsize=9, color='darkorange')
        ax2.tick_params(axis='y', labelcolor='darkorange')
        ax2.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


# ── MoE system full 5-class inference ─────────────────────────────────────────
def moe_full_inference(gate, nonleuk, leuk, dataset_root, device, tau_gate=0.630):
    """Returns (probs [N×5], labels [N]) for the full MoE system."""
    tf  = get_val_transform()
    ds  = ImageFolder(dataset_root, transform=tf)
    ldr = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    gate.eval(); nonleuk.eval(); leuk.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in ldr:
            imgs = imgs.to(device)
            B    = imgs.size(0)   # actual batch size (may be < 32 at last batch)

            # gate: P(leuk) for each image in batch  [B]
            p_leuk_batch    = torch.softmax(gate(imgs), dim=1)[:, 1]       # [B]
            p_nonleuk_batch = 1.0 - p_leuk_batch                           # [B]

            nl_prob_batch = torch.softmax(nonleuk(imgs), dim=1).cpu()      # [B, 3]
            lk_prob_batch = torch.softmax(leuk(imgs),    dim=1).cpu()      # [B, 2]

            p_leuk_batch    = p_leuk_batch.cpu()
            p_nonleuk_batch = p_nonleuk_batch.cpu()

            # assemble 5-class prob vector for every image in the batch
            five = torch.zeros(B, 5)
            five[:, 0] = p_nonleuk_batch * nl_prob_batch[:, 0]   # Normal
            five[:, 1] = p_nonleuk_batch * nl_prob_batch[:, 1]   # OSMF
            five[:, 2] = p_leuk_batch    * lk_prob_batch[:, 0]   # leuk_no_d
            five[:, 3] = p_leuk_batch    * lk_prob_batch[:, 1]   # leuk_with_d
            five[:, 4] = p_nonleuk_batch * nl_prob_batch[:, 2]   # OSCC

            # renormalise row-wise
            five = five / (five.sum(dim=1, keepdim=True) + 1e-8)

            all_probs.append(five.numpy())
            all_labels.append(labels.numpy())   # labels is already a batch tensor

    return np.vstack(all_probs), np.concatenate(all_labels)


# ────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',       default='./data')
    parser.add_argument('--checkpoint_dir', default='./checkpoints_moe')
    parser.add_argument('--output_dir',     default='./calibration_results')
    parser.add_argument('--n_bins',         type=int, default=10)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    gate, nonleuk, leuk = load_all_models(args.checkpoint_dir, device)
    ece_results = {}
    temp_values = {}

    # ── 1. Non-Leuk Expert (3-class: Normal, OSMF, OSCC) ─────────────────────
    print("\n[1/3] Calibrating Non-Leukoplakia Expert...")
    nl_val_loader  = build_filtered_loader(
        os.path.join(args.data_dir, 'val'),
        keep_classes=[0,1,4], remap={0:0,1:1,4:2}
    )
    nl_test_loader = build_filtered_loader(
        os.path.join(args.data_dir, 'test'),
        keep_classes=[0,1,4], remap={0:0,1:1,4:2}
    )

    nl_logits_test, nl_labels_test = get_logits_and_labels(nonleuk, nl_test_loader, device)
    nl_probs_before = torch.softmax(nl_logits_test, dim=1).numpy()

    nl_ts = TemperatureScaledModel(nonleuk)
    T_nl  = nl_ts.fit(nl_val_loader, device)
    temp_values['nonleuk_expert'] = T_nl

    nl_logits_scaled = nl_logits_test / T_nl
    nl_probs_after   = torch.softmax(nl_logits_scaled, dim=1).numpy()
    nl_labels_np     = nl_labels_test.numpy()

    ece_before_nl = compute_ece(nl_probs_before, nl_labels_np, n_bins=15)
    ece_after_nl  = compute_ece(nl_probs_after,  nl_labels_np, n_bins=15)
    print(f"  ECE before scaling: {ece_before_nl:.2f}%")
    print(f"  ECE after  scaling: {ece_after_nl:.2f}%")
    ece_results['nonleuk_expert'] = {
        'before': round(ece_before_nl,2),
        'after':  round(ece_after_nl, 2),
        'temperature': round(T_nl, 4),
        'perclass_before': compute_perclass_ece(
            nl_probs_before, nl_labels_np, ['Normal','OSMF','OSCC']),
        'perclass_after': compute_perclass_ece(
            nl_probs_after,  nl_labels_np, ['Normal','OSMF','OSCC']),
    }

    plot_reliability_diagram(
        nl_probs_before, nl_probs_after, nl_labels_np,
        title="Reliability Diagram — Non-Leukoplakia Expert (EfficientNet-B4)\nClasses: Normal | OSMF | OSCC",
        output_path=Path(args.output_dir) / 'reliability_diagram_nonleuk.png',
        class_names=['Normal','OSMF','OSCC'],
        n_bins=args.n_bins,
    )

    # ── 2. Leuk Expert (2-class: leuk_no_d, leuk_with_d) ─────────────────────
    print("\n[2/3] Calibrating Leukoplakia Expert...")
    lk_val_loader  = build_filtered_loader(
        os.path.join(args.data_dir, 'val'),
        keep_classes=[2,3], remap={2:0,3:1}
    )
    lk_test_loader = build_filtered_loader(
        os.path.join(args.data_dir, 'test'),
        keep_classes=[2,3], remap={2:0,3:1}
    )

    lk_logits_test, lk_labels_test = get_logits_and_labels(leuk, lk_test_loader, device)
    lk_probs_before = torch.softmax(lk_logits_test, dim=1).numpy()

    lk_ts = TemperatureScaledModel(leuk)
    T_lk  = lk_ts.fit(lk_val_loader, device)
    temp_values['leuk_expert'] = T_lk

    lk_logits_scaled = lk_logits_test / T_lk
    lk_probs_after   = torch.softmax(lk_logits_scaled, dim=1).numpy()
    lk_labels_np     = lk_labels_test.numpy()

    ece_before_lk = compute_ece(lk_probs_before, lk_labels_np, n_bins=15)
    ece_after_lk  = compute_ece(lk_probs_after,  lk_labels_np, n_bins=15)
    print(f"  ECE before scaling: {ece_before_lk:.2f}%")
    print(f"  ECE after  scaling: {ece_after_lk:.2f}%")
    ece_results['leuk_expert'] = {
        'before': round(ece_before_lk,2),
        'after':  round(ece_after_lk, 2),
        'temperature': round(T_lk, 4),
        'perclass_before': compute_perclass_ece(
            lk_probs_before, lk_labels_np, ['Leuk-noDys','Leuk-Dys']),
        'perclass_after': compute_perclass_ece(
            lk_probs_after,  lk_labels_np, ['Leuk-noDys','Leuk-Dys']),
    }

    plot_reliability_diagram(
        lk_probs_before, lk_probs_after, lk_labels_np,
        title="Reliability Diagram — Leukoplakia Expert (EfficientNet-B3)\nClasses: Leukoplakia without Dysplasia | Leukoplakia with Dysplasia",
        output_path=Path(args.output_dir) / 'reliability_diagram_leuk.png',
        class_names=['Leuk-noDys','Leuk-Dys'],
        n_bins=args.n_bins,
    )

    # ── 3. Full MoE system (5-class assembled) ─────────────────────────────────
    print("\n[3/3] Computing ECE for full MoE system (5-class)...")
    moe_probs_before, moe_labels = moe_full_inference(
        gate, nonleuk, leuk,
        os.path.join(args.data_dir, 'test'), device
    )

    # For full system temperature scaling, fit a single T on assembled val probs
    moe_probs_val, moe_labels_val = moe_full_inference(
        gate, nonleuk, leuk,
        os.path.join(args.data_dir, 'val'), device
    )

    # Fit T via grid search (full system doesn't have single logit tensor)
    best_T, best_ece = 1.0, compute_ece(moe_probs_before, moe_labels)
    for T_cand in np.linspace(0.5, 3.0, 100):
        # apply T to raw probs via logit-then-scale-then-softmax
        logits_val = np.log(moe_probs_val + 1e-8)
        scaled_val = torch.softmax(
            torch.tensor(logits_val / T_cand, dtype=torch.float32), dim=1
        ).numpy()
        ece_cand = compute_ece(scaled_val, moe_labels_val)
        if ece_cand < best_ece:
            best_ece = ece_cand
            best_T   = T_cand

    temp_values['moe_system'] = round(float(best_T), 4)
    print(f"  MoE system best T = {best_T:.4f}")

    logits_test = np.log(moe_probs_before + 1e-8)
    moe_probs_after = torch.softmax(
        torch.tensor(logits_test / best_T, dtype=torch.float32), dim=1
    ).numpy()

    ece_before_moe = compute_ece(moe_probs_before, moe_labels, n_bins=15)
    ece_after_moe  = compute_ece(moe_probs_after,  moe_labels, n_bins=15)
    print(f"  ECE before scaling: {ece_before_moe:.2f}%")
    print(f"  ECE after  scaling: {ece_after_moe:.2f}%")

    ece_results['moe_system'] = {
        'before': round(ece_before_moe, 2),
        'after':  round(ece_after_moe,  2),
        'temperature': round(float(best_T), 4),
        'perclass_before': compute_perclass_ece(
            moe_probs_before, moe_labels, CLASS_NAMES_5),
        'perclass_after': compute_perclass_ece(
            moe_probs_after,  moe_labels, CLASS_NAMES_5),
    }

    plot_reliability_diagram(
        moe_probs_before, moe_probs_after, moe_labels,
        title="Reliability Diagram — Full MoE System (5-class)\nClasses: Normal | OSMF | Leuk-noDys | Leuk-Dys | OSCC",
        output_path=Path(args.output_dir) / 'reliability_diagram_moe_system.png',
        class_names=CLASS_NAMES_5,
        n_bins=args.n_bins,
    )

    # ── save results ──────────────────────────────────────────────────────────
    with open(Path(args.output_dir) / 'ece_results.json', 'w') as f:
        json.dump(ece_results, f, indent=2)
    with open(Path(args.output_dir) / 'temperature_values.json', 'w') as f:
        json.dump(temp_values, f, indent=2)

    # ── print paper-ready summary ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("  CALIBRATION SUMMARY — paste into paper")
    print("="*60)
    for name, res in ece_results.items():
        print(f"\n  {name}:")
        print(f"    ECE before temperature scaling: {res['before']:.2f}%")
        print(f"    ECE after  temperature scaling: {res['after']:.2f}%")
        print(f"    Temperature T:                  {res['temperature']}")
        if res['after'] < res['before']:
            print(f"    → Temperature scaling improved calibration. Apply T={res['temperature']} at inference.")
        elif res['before'] < 5.0:
            print(f"    → Well-calibrated (ECE < 5%). Temperature scaling not needed.")
        else:
            print(f"    → Temperature scaling did not help (common for binary/small datasets).")
            print(f"      Use original probabilities (T=1.0) for this network.")

    print(f"\n✓ Saved: {args.output_dir}/ece_results.json")
    print(f"✓ Saved: {args.output_dir}/reliability_diagram_*.png")
    print("\nNOTE: If ECE > 5% before scaling, apply temperature scaling at inference")
    print("by dividing logits by the learned T before the final softmax.")
    print("Report both before and after ECE values in the paper.")


if __name__ == '__main__':
    # Required on Windows to prevent multiprocessing spawn errors
    import multiprocessing
    multiprocessing.freeze_support()
    main()