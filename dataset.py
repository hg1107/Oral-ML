"""
dataset_expansion.py
====================
Downloads and integrates all four external datasets into the existing
oral_5class folder structure, adding validated external samples for
Normal (class 0), OSMF (class 1), Leuk_no_d (class 2),
Leuk_with_d (class 3), and OSCC (class 4).

Dataset sources:
  1. Kaggle OSCC Histopathology        → classes 0 (normal), 4 (OSCC)
  2. Mendeley Guwahati H&E (1224 imgs) → classes 0 (normal), 4 (OSCC)
  3. NDB-UFES Mendeley (237 imgs)      → classes 2, 3 (leuk), 4 (OSCC)
  4. ORCHID Zenodo (300k patches)      → classes 0 (normal), 1 (OSMF), 4 (OSCC)

IMPORTANT — download instructions:
  Dataset 1 (Kaggle):
      kaggle datasets download -d ashenafifasilkebede/dataset
      Unzip to: DOWNLOAD_DIR/kaggle_oscc/

  Dataset 2 (Mendeley Guwahati):
      Download from: data.mendeley.com/datasets/ftmp4cvtmb/2
      Unzip to: DOWNLOAD_DIR/mendeley_guwahati/

  Dataset 3 (NDB-UFES):
      Download from: data.mendeley.com/datasets/bbmmm4wgr8/4
      Unzip to: DOWNLOAD_DIR/ndb_ufes/

  Dataset 4 (ORCHID):
      Download from Zenodo link in: nature.com/articles/s41597-024-03836-6
      Unzip to: DOWNLOAD_DIR/orchid/

Usage:
    # Step 1: download all datasets (see instructions above)
    # Step 2: inspect what you downloaded
    python dataset_expansion.py --mode inspect

    # Step 3: merge into existing dataset with train/val/test splits
    python dataset_expansion.py --mode merge --split_ratio 0.70 0.15 0.15

    # Step 4: verify final counts
    python dataset_expansion.py --mode verify

Requirements:
    pip install Pillow numpy tqdm scikit-learn
"""

import os, sys, json, shutil, random, argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ─── PATHS — edit to match your system ───────────────────────────────────────
BASE_DIR     = r"C:\\Users\\harde\\OneDrive\\Desktop\\SRI"
DATA_DIR     = os.path.join(BASE_DIR, "oral_5class")          # existing dataset
DOWNLOAD_DIR = os.path.join(BASE_DIR, "external_datasets")    # where you unzipped downloads
MERGED_DIR   = os.path.join(BASE_DIR, "oral_5class_expanded") # output (new expanded dataset)

# ─── CLASS CONFIG ─────────────────────────────────────────────────────────────
CLASS_FOLDERS = {
    0: "0_normal",
    1: "1_osmf",
    2: "2_leuk_no_d",
    3: "3_leuk_with_d",
    4: "4_oscc",
}
SPLITS = ["train", "val", "test"]

# Target image size for all external images (resize to match existing)
TARGET_SIZE = (2048, 1536)  # preserve original resolution; resize only if much larger
MAX_DIM     = 4096          # images larger than this will be downsampled

SEED = 42
random.seed(SEED); np.random.seed(SEED)

# ─── UTILS ────────────────────────────────────────────────────────────────────
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

def is_image(path):
    return Path(path).suffix.lower() in IMG_EXTS

def list_images(folder):
    imgs = []
    for root, _, files in os.walk(folder):
        for f in files:
            if is_image(f):
                imgs.append(os.path.join(root, f))
    return sorted(imgs)

def safe_copy(src, dst):
    """Copy image, converting to PNG and validating it opens correctly."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        img = Image.open(src).convert("RGB")
        # Optionally downsample very large images
        w, h = img.size
        if max(w, h) > MAX_DIM:
            scale = MAX_DIM / max(w, h)
            img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
        dst_png = os.path.splitext(dst)[0] + ".png"
        img.save(dst_png, "PNG")
        return dst_png
    except Exception as e:
        print(f"  SKIP {os.path.basename(src)}: {e}")
        return None

def count_split(root):
    counts = {}
    for split in SPLITS:
        counts[split] = {}
        for cls_id, cls_name in CLASS_FOLDERS.items():
            folder = os.path.join(root, split, cls_name)
            n = len([f for f in os.listdir(folder) if is_image(f)]) if os.path.exists(folder) else 0
            counts[split][cls_name] = n
    return counts

# ─── MODE: INSPECT ────────────────────────────────────────────────────────────
def inspect_downloads():
    print("="*60)
    print("INSPECTING DOWNLOADED DATASETS")
    print("="*60)

    datasets_info = {
        "kaggle_oscc":        os.path.join(DOWNLOAD_DIR, "kaggle_oscc"),
        "mendeley_guwahati":  os.path.join(DOWNLOAD_DIR, "mendeley_guwahati"),
        "ndb_ufes":           os.path.join(DOWNLOAD_DIR, "ndb_ufes"),
        "orchid":             os.path.join(DOWNLOAD_DIR, "orchid"),
    }

    for name, path in datasets_info.items():
        print(f"\n[{name}]  →  {path}")
        if not os.path.exists(path):
            print(f"  NOT FOUND — download and unzip to this path first.")
            continue
        imgs = list_images(path)
        print(f"  Total images found: {len(imgs)}")
        # Show directory tree (2 levels)
        for root, dirs, files in os.walk(path):
            depth = root.replace(path, "").count(os.sep)
            if depth > 2: continue
            indent = "  " * (depth+1)
            n_imgs = len([f for f in files if is_image(f)])
            print(f"{indent}{os.path.basename(root)}/  ({n_imgs} images)")
            if depth == 2: dirs.clear()  # don't recurse further in display

    print("\n\nEXISTING DATASET COUNTS:")
    counts = count_split(DATA_DIR)
    total_existing = 0
    for split in SPLITS:
        print(f"\n  {split}/")
        for cls_name, n in counts[split].items():
            print(f"    {cls_name}: {n}")
            total_existing += n
    print(f"\n  TOTAL: {total_existing}")

# ─── DATASET-SPECIFIC PARSERS ─────────────────────────────────────────────────
def parse_kaggle_oscc(base):
    """
    Kaggle OSCC dataset structure (ashenafifasilkebede):
    Typically: Normal/ and OSCC/ or similar.
    Returns list of (filepath, class_id) tuples.
    """
    samples = []
    print(f"\n  Parsing Kaggle OSCC from: {base}")

    # Try common folder name patterns
    normal_candidates = ["Normal", "normal", "NORMAL", "Benign", "benign",
                         "Normal Oral Mucosa", "0_normal"]
    oscc_candidates   = ["OSCC", "oscc", "Cancer", "cancer", "Malignant",
                         "malignant", "4_oscc"]

    def search(candidates, class_id):
        found = []
        for root, dirs, files in os.walk(base):
            for d in dirs:
                if d in candidates:
                    folder = os.path.join(root, d)
                    imgs = list_images(folder)
                    print(f"    Found {len(imgs)} images in {d}/ → class {class_id}")
                    for img in imgs:
                        found.append((img, class_id))
        return found

    normal_imgs = search(normal_candidates, 0)
    oscc_imgs   = search(oscc_candidates,   4)

    if not normal_imgs and not oscc_imgs:
        # Fallback: list all subdirs and let user inspect
        print("  WARNING: Could not auto-detect class folders.")
        print("  Subdirectories found:")
        for item in os.listdir(base):
            if os.path.isdir(os.path.join(base, item)):
                n = len(list_images(os.path.join(base, item)))
                print(f"    {item}/  ({n} images)")
        print("  Please edit parse_kaggle_oscc() to match your folder names.")
    else:
        samples.extend(normal_imgs)
        samples.extend(oscc_imgs)
    return samples

def parse_mendeley_guwahati(base):
    """
    Guwahati H&E dataset: 89+201 normal, 439+495 OSCC across 100x and 400x.
    Typical structure: 100x/Normal, 100x/OSCC, 400x/Normal, 400x/OSCC
    """
    samples = []
    print(f"\n  Parsing Mendeley Guwahati from: {base}")
    for root, dirs, files in os.walk(base):
        for d in dirs:
            folder = os.path.join(root, d)
            imgs   = list_images(folder)
            if not imgs: continue
            d_lower = d.lower()
            if any(x in d_lower for x in ["normal", "healthy", "benign"]):
                print(f"    {d}/  → class 0 (normal), {len(imgs)} images")
                for img in imgs: samples.append((img, 0))
            elif any(x in d_lower for x in ["oscc", "cancer", "carcinoma", "malignant"]):
                print(f"    {d}/  → class 4 (oscc), {len(imgs)} images")
                for img in imgs: samples.append((img, 4))
    if not samples:
        print("  WARNING: No images auto-detected. Check folder names:")
        for item in os.listdir(base):
            if os.path.isdir(os.path.join(base, item)):
                print(f"    {item}/")
    return samples

def parse_ndb_ufes(base):
    """
    NDB-UFES: 89 leuk_with_d, 57 leuk_no_d, 91 OSCC
    Typical folders: leukoplakia_with_dysplasia/, leukoplakia_without_dysplasia/, oscc/
    """
    samples = []
    print(f"\n  Parsing NDB-UFES from: {base}")
    for root, dirs, files in os.walk(base):
        for d in dirs:
            folder = os.path.join(root, d)
            imgs   = list_images(folder)
            if not imgs: continue
            d_lower = d.lower().replace("-","_").replace(" ","_")
            if "without" in d_lower or "no_d" in d_lower or "mild" in d_lower:
                print(f"    {d}/  → class 2 (leuk_no_d), {len(imgs)} images")
                for img in imgs: samples.append((img, 2))
            elif "with" in d_lower and ("dysplas" in d_lower or "d_" in d_lower):
                print(f"    {d}/  → class 3 (leuk_with_d), {len(imgs)} images")
                for img in imgs: samples.append((img, 3))
            elif "leuk" in d_lower:
                # Ambiguous — flag for manual review
                print(f"    {d}/  → AMBIGUOUS leukoplakia ({len(imgs)} imgs) — check manually")
            elif any(x in d_lower for x in ["oscc","carcinoma","cancer","malignant"]):
                print(f"    {d}/  → class 4 (oscc), {len(imgs)} images")
                for img in imgs: samples.append((img, 4))
    if not samples:
        print("  WARNING: No images auto-detected. Check folder names:")
        for item in os.listdir(base):
            if os.path.isdir(os.path.join(base, item)):
                n = len(list_images(os.path.join(base, item)))
                print(f"    {item}/  ({n} images)")
    return samples

def parse_orchid(base):
    """
    ORCHID: Normal, OSMF, OSCC (WD/MD/PD). 300k patches.
    Strategy: take a balanced subset (max_per_class) to avoid overwhelming OSCC further.
    All OSCC grades (WD/MD/PD) are merged into class 4.
    """
    MAX_PER_CLASS = 2000  # cap per class to avoid extreme imbalance
    samples = []
    print(f"\n  Parsing ORCHID from: {base}")
    class_buckets = defaultdict(list)

    for root, dirs, files in os.walk(base):
        for d in dirs:
            folder  = os.path.join(root, d)
            imgs    = list_images(folder)
            if not imgs: continue
            d_lower = d.lower().replace("-","_").replace(" ","_")
            if any(x in d_lower for x in ["normal","healthy"]):
                cls = 0
            elif "osmf" in d_lower or "submucos" in d_lower or "fibrosis" in d_lower:
                cls = 1
            elif any(x in d_lower for x in ["oscc","carcinoma","cancer","malignant",
                                              "well_diff","moderately","poorly","wd","md","pd"]):
                cls = 4
            else:
                continue
            print(f"    {d}/  → class {cls}, {len(imgs)} images")
            class_buckets[cls].extend(imgs)

    if not class_buckets:
        print("  WARNING: No ORCHID images auto-detected.")
        return []

    rng = random.Random(SEED)
    for cls, imgs in class_buckets.items():
        rng.shuffle(imgs)
        selected = imgs[:MAX_PER_CLASS]
        print(f"  Class {cls}: {len(imgs)} total → selecting {len(selected)}")
        for img in selected: samples.append((img, cls))
    return samples

# ─── MODE: MERGE ──────────────────────────────────────────────────────────────
def merge_datasets(split_ratio):
    """
    1. Copy existing oral_5class splits to MERGED_DIR (preserving splits)
    2. Collect all external samples
    3. Split external samples 70/15/15 stratified
    4. Copy to MERGED_DIR with unique filenames
    5. Print final counts
    """
    print("="*60)
    print("MERGING DATASETS")
    print("="*60)

    # Step 1: copy existing dataset
    print("\nStep 1: Copying existing dataset...")
    if os.path.exists(MERGED_DIR):
        print(f"  {MERGED_DIR} already exists. Remove it first if you want a clean merge.")
    for split in SPLITS:
        for cls_id, cls_name in CLASS_FOLDERS.items():
            src = os.path.join(DATA_DIR, split, cls_name)
            dst = os.path.join(MERGED_DIR, split, cls_name)
            os.makedirs(dst, exist_ok=True)
            if os.path.exists(src):
                existing = [f for f in os.listdir(src) if is_image(f)]
                for f in existing:
                    dst_f = os.path.join(dst, f)
                    if not os.path.exists(dst_f):
                        shutil.copy2(os.path.join(src, f), dst_f)
                print(f"  Copied {len(existing)} images to {split}/{cls_name}")

    # Step 2: parse all external datasets
    print("\nStep 2: Parsing external datasets...")
    all_external = []

    kaggle_base   = os.path.join(DOWNLOAD_DIR, "kaggle_oscc")
    guwahati_base = os.path.join(DOWNLOAD_DIR, "mendeley_guwahati")
    ndb_base      = os.path.join(DOWNLOAD_DIR, "ndb_ufes")
    orchid_base   = os.path.join(DOWNLOAD_DIR, "orchid")

    if os.path.exists(kaggle_base):
        all_external.extend(parse_kaggle_oscc(kaggle_base))
    if os.path.exists(guwahati_base):
        all_external.extend(parse_mendeley_guwahati(guwahati_base))
    if os.path.exists(ndb_base):
        all_external.extend(parse_ndb_ufes(ndb_base))
    if os.path.exists(orchid_base):
        all_external.extend(parse_orchid(orchid_base))

    if not all_external:
        print("\nNo external samples found. Check DOWNLOAD_DIR paths.")
        return

    # Group by class
    by_class = defaultdict(list)
    for path, cls_id in all_external:
        by_class[cls_id].append(path)

    print(f"\nExternal samples by class:")
    for cls_id, paths in sorted(by_class.items()):
        print(f"  Class {cls_id} ({CLASS_FOLDERS[cls_id]}): {len(paths)}")

    # Step 3: stratified split of external samples
    print("\nStep 3: Splitting external samples...")
    train_r, val_r, test_r = split_ratio
    split_samples = {s: [] for s in SPLITS}

    for cls_id, paths in by_class.items():
        rng_state = random.Random(SEED + cls_id)
        rng_state.shuffle(paths)
        n     = len(paths)
        n_val  = max(1, int(n * val_r))
        n_test = max(1, int(n * test_r))
        n_train = n - n_val - n_test
        split_samples["train"].extend([(p, cls_id) for p in paths[:n_train]])
        split_samples["val"].extend(  [(p, cls_id) for p in paths[n_train:n_train+n_val]])
        split_samples["test"].extend( [(p, cls_id) for p in paths[n_train+n_val:]])

    # Step 4: copy external samples to merged dir
    print("\nStep 4: Copying external samples...")
    counters = defaultdict(int)

    for split, samples in split_samples.items():
        print(f"\n  {split}/  ({len(samples)} samples)")
        for src_path, cls_id in tqdm(samples, desc=f"  {split}", leave=False):
            cls_name = CLASS_FOLDERS[cls_id]
            counters[f"{split}_{cls_name}"] += 1
            cnt = counters[f"{split}_{cls_name}"]
            dst = os.path.join(MERGED_DIR, split, cls_name, f"ext_{cls_name}_{cnt:06d}.png")
            if os.path.exists(dst): continue
            safe_copy(src_path, dst)

    # Step 5: print final counts
    print("\n\n" + "="*60)
    print("FINAL MERGED DATASET COUNTS")
    print("="*60)
    final = count_split(MERGED_DIR)
    grand_total = 0
    for split in SPLITS:
        split_total = sum(final[split].values())
        grand_total += split_total
        print(f"\n{split}/ ({split_total} images)")
        for cls_name, n in final[split].items():
            print(f"  {cls_name}: {n}")
    print(f"\nGrand total: {grand_total}")

    # Save manifest
    manifest_path = os.path.join(MERGED_DIR, "dataset_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({"split_counts": final, "grand_total": grand_total,
                   "sources": ["oral_5class_original", "kaggle_oscc",
                               "mendeley_guwahati", "ndb_ufes", "orchid"]}, f, indent=2)
    print(f"\nManifest saved: {manifest_path}")

# ─── MODE: VERIFY ─────────────────────────────────────────────────────────────
def verify_merged():
    print("="*60)
    print("VERIFYING MERGED DATASET")
    print("="*60)

    if not os.path.exists(MERGED_DIR):
        print("Merged dataset not found. Run with --mode merge first.")
        return

    print("\nChecking all images open correctly...")
    errors = []
    for split in SPLITS:
        for cls_id, cls_name in CLASS_FOLDERS.items():
            folder = os.path.join(MERGED_DIR, split, cls_name)
            if not os.path.exists(folder): continue
            for f in tqdm(os.listdir(folder), desc=f"{split}/{cls_name}", leave=False):
                if not is_image(f): continue
                try:
                    img = Image.open(os.path.join(folder, f))
                    img.verify()
                except Exception as e:
                    errors.append(f"{split}/{cls_name}/{f}: {e}")

    if errors:
        print(f"\n{len(errors)} corrupt images found:")
        for e in errors[:20]: print(f"  {e}")
        print("\nRemoving corrupt images...")
        for err in errors:
            parts = err.split(":")
            path = os.path.join(MERGED_DIR, parts[0].strip())
            if os.path.exists(path): os.remove(path)
    else:
        print("\nAll images valid.")

    counts = count_split(MERGED_DIR)
    grand_total = 0
    for split in SPLITS:
        split_total = sum(counts[split].values())
        grand_total += split_total
        print(f"\n{split}/ ({split_total})")
        for cls_name, n in counts[split].items():
            print(f"  {cls_name}: {n}")
    print(f"\nGrand total: {grand_total}")

    # Class balance report
    train_counts = {k: v for k, v in counts["train"].items()}
    max_c = max(train_counts.values()); min_c = min(train_counts.values())
    ratio = max_c / min_c if min_c > 0 else float("inf")
    print(f"\nImbalance ratio (max/min in train): {ratio:.1f}x")
    if ratio > 10:
        print("  WARNING: Severe imbalance remains. Consider additional augmentation or oversampling.")
    else:
        print("  Imbalance is within manageable range for focal loss + weighted sampler.")

# ─── GENERATE UPDATED PAPER TABLE 1 ──────────────────────────────────────────
def print_table1_values():
    """Prints the values needed to update Table 1 in the paper."""
    counts = count_split(MERGED_DIR if os.path.exists(MERGED_DIR) else DATA_DIR)
    print("\nUpdated Table 1 values for paper:")
    print(f"{'Class':<30} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-"*58)
    for cls_id, cls_name in CLASS_FOLDERS.items():
        tr = counts.get("train",{}).get(cls_name,0)
        va = counts.get("val",{}).get(cls_name,0)
        te = counts.get("test",{}).get(cls_name,0)
        tot = tr+va+te
        print(f"{cls_name:<30} {tr:>8} {va:>8} {te:>8} {tot:>8}")

# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset expansion pipeline")
    parser.add_argument("--mode", choices=["inspect","merge","verify","table"],
                        default="inspect",
                        help="inspect: show what was downloaded | merge: combine datasets | verify: check integrity | table: print Table 1 values")
    parser.add_argument("--split_ratio", nargs=3, type=float, default=[0.70, 0.15, 0.15],
                        help="Train / Val / Test split ratios for external data (default: 0.70 0.15 0.15)")
    args = parser.parse_args()

    if args.mode == "inspect":
        inspect_downloads()
    elif args.mode == "merge":
        assert abs(sum(args.split_ratio) - 1.0) < 1e-6, "Split ratios must sum to 1.0"
        merge_datasets(args.split_ratio)
    elif args.mode == "verify":
        verify_merged()
    elif args.mode == "table":
        print_table1_values()