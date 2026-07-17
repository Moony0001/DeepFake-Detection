"""
build_dataset.py — Build a clean, provenance-tracked, leakage-controlled dataset
for deepfake detection (GAN-edit detection primary task; DFDC face-swap as OOD test).

What it does
------------
1. Scans the three downloaded source folders.
2. Renders every selected image once to a canonical 256x256 PNG under data/clean/images/.
3. Writes data/clean/manifest.csv (single source of truth) with full provenance.
4. Assigns splits: group-aware, source-stratified 70/15/15 for the core GAN task;
   DFDC goes entirely to an `ood_dfdc` test split, sampled BY VIDEO to avoid
   near-duplicate-frame leakage.

Re-running is cheap: already-rendered images are skipped (idempotent).
All knobs are in the CONFIG block below.
"""

import os
import csv
import random
from collections import defaultdict
from functools import partial
from multiprocessing import Pool, cpu_count

from PIL import Image

# ----------------------------- CONFIG -----------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root; this file lives in src/
OUT_DIR = os.path.join(ROOT, "data", "clean")
IMG_DIR = os.path.join(OUT_DIR, "images")

SIZE = (256, 256)          # canonical render size
RESAMPLE = Image.LANCZOS
SEED = 1
SPLIT_FRACS = (0.70, 0.15, 0.15)   # train / val / test for the core task

INCLUDE_CELEBA = False     # off for the core split (JPEG-only-real => format shortcut)
DFDC_MAX_PER_VIDEO = 25    # cap frames per DFDC video for the OOD test
DFDC_CLASS_CAP = 3000      # cap per class (real/fake) for the OOD test

IMG_EXTS = (".png", ".jpg", ".jpeg")

# source name, list of dirs, label, manip_family, group_mode, in_core, cap
FF = os.path.join(ROOT, "faceforensics dataset", "faceforensics_dataset")
DFDC = os.path.join(ROOT, "dfdc face")
CELEB = os.path.join(ROOT, "50kceleb", "Celebrity_Faces_Dataset")

SOURCES = [
    # name        dirs                                          label manip      group   core   cap
    ("ffhq",     [os.path.join(FF, "ffhq")],                     0,   "real",    "stem", True,  None),
    ("stargan",  [os.path.join(FF, "stargan")],                  1,   "gan",     "stem", True,  None),
    ("faceapp",  [os.path.join(FF, "faceapp")],                  1,   "gan",     "stem", True,  None),
    ("celeba",   [CELEB],                                        0,   "real",    "stem", False, 15000),
    ("dfdc_real",[os.path.join(DFDC, "train", "real"),
                  os.path.join(DFDC, "validation", "real")],     0,   "real",    "video","ood", DFDC_CLASS_CAP),
    ("dfdc_fake",[os.path.join(DFDC, "train", "fake"),
                  os.path.join(DFDC, "validation", "fake")],     1,   "faceswap","video","ood", DFDC_CLASS_CAP),
]
# ------------------------------------------------------------------


def group_of(name, mode):
    return name.split("_")[0] if mode == "video" else os.path.splitext(name)[0]


def gather(spec):
    """Return list of (src_path, source, label, manip, group_id) after caps."""
    name, dirs, label, manip, gmode, core, cap = spec
    items = []
    for d in dirs:
        if not os.path.isdir(d):
            print(f"  [warn] missing dir: {d}")
            continue
        for f in os.listdir(d):
            if f.lower().endswith(IMG_EXTS):
                items.append((os.path.join(d, f), f))

    # per-video cap for DFDC, drawn across as many videos as possible
    if gmode == "video":
        groups = defaultdict(list)
        for path, f in items:
            groups[group_of(f, gmode)].append((path, f))
        kept = []
        for g, lst in groups.items():
            random.shuffle(lst)
            kept.extend(lst[:DFDC_MAX_PER_VIDEO])
        items = kept

    random.shuffle(items)
    if cap:
        items = items[:cap]

    return [(p, name, label, manip, group_of(f, gmode)) for p, f in items]


def assign_splits(rows):
    """Group-aware, per-source 70/15/15 for core sources; DFDC -> ood_dfdc."""
    by_source_group = defaultdict(set)
    for r in rows:
        by_source_group[r["source"]].add(r["group_id"])

    group_split = {}
    for source, groups in by_source_group.items():
        if source.startswith("dfdc"):
            for g in groups:
                group_split[(source, g)] = "ood_dfdc"
            continue
        if source == "celeba" and not INCLUDE_CELEBA:
            for g in groups:
                group_split[(source, g)] = "celeba_pool"
            continue
        groups = sorted(groups)
        random.Random(SEED).shuffle(groups)
        n = len(groups)
        n_tr = int(SPLIT_FRACS[0] * n)
        n_va = int((SPLIT_FRACS[0] + SPLIT_FRACS[1]) * n)
        for i, g in enumerate(groups):
            group_split[(source, g)] = "train" if i < n_tr else "val" if i < n_va else "test"

    for r in rows:
        r["split"] = group_split[(r["source"], r["group_id"])]
    return rows


def render(row, size, img_dir):
    """Render one image to canonical PNG; fill in orig dims. Idempotent."""
    out_rel = os.path.join(row["source"], os.path.splitext(os.path.basename(row["_src"]))[0] + ".png")
    out_abs = os.path.join(img_dir, out_rel)
    try:
        with Image.open(row["_src"]) as im:
            row["orig_w"], row["orig_h"] = im.size
            row["orig_format"] = (im.format or "").lower()
            if not os.path.exists(out_abs):
                im.convert("RGB").resize(size, RESAMPLE).save(out_abs, "PNG")
        row["rel_path"] = out_rel
        return row
    except Exception as e:
        print(f"  [skip] {row['_src']}: {e}")
        return None


def main():
    random.seed(SEED)
    print(f"Output -> {OUT_DIR}")
    for spec in SOURCES:
        os.makedirs(os.path.join(IMG_DIR, spec[0]), exist_ok=True)

    # 1. gather candidate files
    rows = []
    for spec in SOURCES:
        if spec[0] == "celeba" and not INCLUDE_CELEBA:
            continue
        got = gather(spec)
        print(f"  {spec[0]:10s}: {len(got)} images")
        for p, source, label, manip, gid in got:
            rows.append({"_src": p, "source": source, "label": label,
                         "manip_family": manip, "group_id": gid})

    # 2. render in parallel
    print(f"Rendering {len(rows)} images on {cpu_count()} cores ...")
    with Pool(cpu_count()) as pool:
        rendered = [r for r in pool.imap_unordered(
            partial(render, size=SIZE, img_dir=IMG_DIR), rows, chunksize=64) if r]

    # 3. assign splits
    rendered = assign_splits(rendered)

    # 4. write manifest + split CSVs
    cols = ["rel_path", "source", "label", "manip_family", "group_id",
            "split", "orig_w", "orig_h", "orig_format"]
    os.makedirs(os.path.join(OUT_DIR, "splits"), exist_ok=True)
    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rendered)
    for split in ("train", "val", "test", "ood_dfdc"):
        sub = [r for r in rendered if r["split"] == split]
        with open(os.path.join(OUT_DIR, "splits", f"{split}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(sub)

    # 5. summary
    print("\n=== Summary (images x split x label) ===")
    counts = defaultdict(lambda: [0, 0])
    for r in rendered:
        counts[r["split"]][r["label"]] += 1
    for split in ("train", "val", "test", "ood_dfdc", "celeba_pool"):
        if split in counts:
            real, fake = counts[split]
            print(f"  {split:12s} real={real:6d}  fake={fake:6d}  total={real + fake:6d}")
    print(f"\nManifest: {os.path.join(OUT_DIR, 'manifest.csv')}  ({len(rendered)} rows)")


if __name__ == "__main__":
    main()
