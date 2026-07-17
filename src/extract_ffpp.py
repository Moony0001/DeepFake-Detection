"""
extract_ffpp.py — Pull face crops out of the FaceForensics++ (C23) VIDEOS so we can
use them as a BRAND-NEW, never-studied test for our model.

Why this exists: FF++ C23 is raw .mp4 videos (face + background), but our model was
trained on tight 256x256 face crops. So we grab a few frames per video, detect the
face, crop it with a margin, resize to 256x256, and save as PNG — matching our format.

We keep:
  - original      -> REAL faces
  - Deepfakes     -> FAKE (face-swap, the classic kind)
  - Face2Face     -> FAKE (reenactment = puppeteering expressions; a NEW kind)
  - NeuralTextures-> FAKE (reenactment; a NEW kind)

Output: data/ffpp_unseen/images/<method>/<video>_<frame>.png  +  manifest.csv
Run with the project venv:   .venv/bin/python src/extract_ffpp.py
"""

import os
import csv
import cv2
import numpy as np
from multiprocessing import Pool, cpu_count

# ----------------------------- CONFIG -----------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root; this file lives in src/
FF_ROOT = os.path.join(ROOT, "FaceForensics ( C23++)", "FaceForensics++_C23")
OUT_DIR = os.path.join(ROOT, "data", "ffpp_unseen")
IMG_DIR = os.path.join(OUT_DIR, "images")

SIZE = 256
MARGIN = 0.30          # extra space around the detected face box
FRAMES_PER_VIDEO = 2   # frames sampled per video
FACE_SCALE = 1.3       # Haar detector settings
FACE_NEIGHBORS = 5

# method -> (label, manip_kind, how many videos to use)
METHODS = {
    "original":       (0, "real",      700),
    "Deepfakes":      (1, "faceswap",  350),
    "Face2Face":      (1, "reenact",   350),
    "NeuralTextures": (1, "reenact",   350),
}
SEED = 1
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
    """Return list of saved rows for one video."""
    method, label, kind, path = task
    stem = os.path.splitext(os.path.basename(path))[0]
    rows = []
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release(); return rows
    fracs = np.linspace(0.2, 0.8, FRAMES_PER_VIDEO)
    for k, fr in enumerate(fracs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * fr))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = _CASCADE.detectMultiScale(gray, FACE_SCALE, FACE_NEIGHBORS)
        if len(faces) == 0:
            continue
        box = max(faces, key=lambda b: b[2] * b[3])   # largest face
        crop = crop_face(frame, box)
        if crop is None:
            continue
        rel = os.path.join(method, f"{stem}_{k}.png")
        out_abs = os.path.join(IMG_DIR, rel)
        if not os.path.exists(out_abs):
            cv2.imwrite(out_abs, crop)
        rows.append({"rel_path": rel, "manip_method": method, "manip_kind": kind,
                     "label": label, "group_id": stem})
    cap.release()
    return rows


def main():
    import random
    random.seed(SEED)
    for m in METHODS:
        os.makedirs(os.path.join(IMG_DIR, m), exist_ok=True)

    tasks = []
    for method, (label, kind, n_videos) in METHODS.items():
        d = os.path.join(FF_ROOT, method)
        vids = sorted(f for f in os.listdir(d) if f.endswith(".mp4"))
        random.shuffle(vids)
        for v in vids[:n_videos]:
            tasks.append((method, label, kind, os.path.join(d, v)))
    print(f"Extracting from {len(tasks)} videos on {cpu_count()} cores ...")

    all_rows = []
    with Pool(cpu_count(), initializer=_init_worker) as pool:
        for i, rows in enumerate(pool.imap_unordered(process_video, tasks, chunksize=8)):
            all_rows.extend(rows)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(tasks)} videos done, {len(all_rows)} faces saved")

    cols = ["rel_path", "manip_method", "manip_kind", "label", "group_id"]
    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(all_rows)

    print("\n=== Summary (faces saved) ===")
    from collections import Counter
    c = Counter(r["manip_method"] for r in all_rows)
    for m in METHODS:
        print(f"  {m:16s} {c.get(m, 0):5d}")
    real = sum(1 for r in all_rows if r["label"] == 0)
    fake = sum(1 for r in all_rows if r["label"] == 1)
    print(f"  TOTAL real={real}  fake={fake}")
    print(f"\nManifest: {os.path.join(OUT_DIR, 'manifest.csv')}")


if __name__ == "__main__":
    main()
