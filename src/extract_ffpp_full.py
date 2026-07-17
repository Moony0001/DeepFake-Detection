"""
extract_ffpp_full.py — Build the FULL FaceForensics++ face-crop set for V6
(training on the FF++ world + the FaceShifter unseen-method exam).

Design (anti-leak): every video has a TARGET ID (fake `000_003.mp4` was built from
real `000.mp4`). We split the 1000 target IDs 720/140/140 into train/val/test, and
EVERYTHING sharing a target ID stays on the same side. So test photos — real or fake —
come from people/scenes the model never saw in any form.

What we extract (per video, evenly spaced mid-frames):
  original        x4 frames -> REAL            (study + exams)
  Deepfakes       x2        -> FAKE faceswap   (studied method)
  Face2Face       x2        -> FAKE reenact    (studied method)
  NeuralTextures  x2        -> FAKE reenact    (studied method)
  FaceShifter     x2        -> FAKE faceswap   (NEVER studied -> the unseen-method exam)

Output: data/ffpp_full/images/<method>/<stem>_<k>.png + manifest.csv
        (columns incl. target_id and split — the notebook just reads them)
Run:    .venv/bin/python src/extract_ffpp_full.py  (idempotent; skips existing crops)
"""

import os
import csv
import random
import cv2
import numpy as np
from multiprocessing import Pool, cpu_count

# ----------------------------- CONFIG -----------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root; this file lives in src/
FF_ROOT = os.path.join(ROOT, "FaceForensics ( C23++)", "FaceForensics++_C23")
OUT_DIR = os.path.join(ROOT, "data", "ffpp_full")
IMG_DIR = os.path.join(OUT_DIR, "images")

SIZE = 256
MARGIN = 0.30
FACE_SCALE = 1.3
FACE_NEIGHBORS = 5

# method -> (label, manip_kind, frames_per_video)
METHODS = {
    "original":       (0, "real",     4),
    "Deepfakes":      (1, "faceswap", 2),
    "Face2Face":      (1, "reenact",  2),
    "NeuralTextures": (1, "reenact",  2),
    "FaceShifter":    (1, "faceswap", 2),   # held-out unseen method
}
SPLIT_SEED = 7
N_TRAIN, N_VAL = 720, 140   # of 1000 target IDs; rest (140) = test
# ------------------------------------------------------------------

_CASCADE = None
def _init_worker():
    global _CASCADE
    _CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def crop_face(frame, box):
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    side = int(max(w, h) * (1 + 2 * MARGIN))
    H, W = frame.shape[:2]
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(W, x0 + side));     y1 = int(min(H, y0 + side))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def process_video(task):
    method, label, kind, n_frames, path = task
    stem = os.path.splitext(os.path.basename(path))[0]
    target_id = stem.split("_")[0]
    rows = []
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release(); return rows
    for k, fr in enumerate(np.linspace(0.2, 0.8, n_frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * fr))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _CASCADE.detectMultiScale(gray, FACE_SCALE, FACE_NEIGHBORS)
        if len(faces) == 0:
            continue
        crop = crop_face(frame, max(faces, key=lambda b: b[2] * b[3]))
        if crop is None:
            continue
        rel = os.path.join(method, f"{stem}_{k}.png")
        out_abs = os.path.join(IMG_DIR, rel)
        if not os.path.exists(out_abs):
            cv2.imwrite(out_abs, crop)
        rows.append({"rel_path": rel, "manip_method": method, "manip_kind": kind,
                     "label": label, "group_id": stem, "target_id": target_id})
    cap.release()
    return rows


def main():
    for m in METHODS:
        os.makedirs(os.path.join(IMG_DIR, m), exist_ok=True)

    # split the 1000 target IDs once; everything follows its target
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(FF_ROOT, "original"))
                 if f.endswith(".mp4"))
    random.Random(SPLIT_SEED).shuffle(ids)
    id_split = {}
    for i, t in enumerate(ids):
        id_split[t] = "train" if i < N_TRAIN else "val" if i < N_TRAIN + N_VAL else "test"

    tasks = []
    for method, (label, kind, n_frames) in METHODS.items():
        d = os.path.join(FF_ROOT, method)
        for f in sorted(os.listdir(d)):
            if f.endswith(".mp4"):
                tasks.append((method, label, kind, n_frames, os.path.join(d, f)))
    print(f"Extracting from {len(tasks)} videos on {cpu_count()} cores ...")

    all_rows = []
    with Pool(cpu_count(), initializer=_init_worker) as pool:
        for i, rows in enumerate(pool.imap_unordered(process_video, tasks, chunksize=8)):
            all_rows.extend(rows)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(tasks)} videos done, {len(all_rows)} faces saved")

    for r in all_rows:
        r["split"] = id_split[r["target_id"]]

    cols = ["rel_path", "manip_method", "manip_kind", "label", "group_id", "target_id", "split"]
    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(all_rows)

    print("\n=== Summary (faces x method x split) ===")
    from collections import Counter
    c = Counter((r["manip_method"], r["split"]) for r in all_rows)
    for m in METHODS:
        tr, va, te = c.get((m, "train"), 0), c.get((m, "val"), 0), c.get((m, "test"), 0)
        print(f"  {m:16s} train={tr:5d}  val={va:4d}  test={te:4d}")
    print(f"\nManifest: {os.path.join(OUT_DIR, 'manifest.csv')}  ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
