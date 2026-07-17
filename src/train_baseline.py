"""
train_baseline.py — The simple "first model" for real-vs-fake face detection.

Goal of this file: keep it PLAIN. One basic model, trained honestly, so we get a
trustworthy starting score that every future change can be compared against.

How it works, in one breath:
  - It reads the clean photos we just built (using the split CSVs).
  - It uses a ready-made model (ResNet-18) that already knows how to "see",
    and teaches it the one new skill: is this face real or fake?
  - It studies on the train pile, checks itself on the val pile, and only at the
    very end takes the exam (test pile) and the surprise exam (DFDC pile).

Where to run it:
  - Built to run on Kaggle (free GPU). Just set DATA_DIR to your Kaggle dataset path.
  - Can also run on your laptop if you install torch, but the laptop GPU is small,
    so lower BATCH_SIZE to ~16 there.

Run it with:   python train_baseline.py
"""

import os
import csv
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score

# ============================ SETTINGS (the knobs) ============================
# Where the clean photos live. CHANGE THIS to your Kaggle path when on Kaggle,
# e.g. "/kaggle/input/your-clean-dataset-name".
DATA_DIR   = "data/clean"

IMG_INPUT  = 224      # the model looks at 224x224 crops (our photos are 256x256)
BATCH_SIZE = 64       # how many photos it looks at per step. Use ~16 on a small laptop GPU.
EPOCHS     = 12       # how many full passes over the study pile
MAX_LR     = 5e-4     # how big the learning steps get (kept gentle on purpose)
NUM_WORKERS = 4       # background helpers that load photos
SEED       = 1
MODEL_OUT  = "models/baseline.pt"   # where we save the best model

# Standard "recipe" numbers for models that learned from everyday photos.
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =============================================================================


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ----------------------------- The photo reader ------------------------------
class FaceDataset(Dataset):
    """Reads one split CSV (train/val/test) and serves (photo, label) pairs."""

    def __init__(self, csv_path, images_root, train):
        with open(csv_path) as f:
            self.rows = list(csv.DictReader(f))
        self.images_root = images_root

        if train:
            # Mild changes during study so the model doesn't just memorise photos.
            self.tf = transforms.Compose([
                transforms.RandomCrop(IMG_INPUT),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            # No random changes when checking/examining — we want a steady score.
            self.tf = transforms.Compose([
                transforms.CenterCrop(IMG_INPUT),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(os.path.join(self.images_root, row["rel_path"])).convert("RGB")
        return self.tf(img), int(row["label"])


def make_loader(split, images_root, train):
    csv_path = os.path.join(DATA_DIR, "splits", f"{split}.csv")
    ds = FaceDataset(csv_path, images_root, train=train)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=train,
                        num_workers=NUM_WORKERS, pin_memory=True, drop_last=train)
    print(f"  {split:9s}: {len(ds)} photos")
    return loader


# ------------------------------- The model -----------------------------------
def build_model():
    """A ready-made ResNet-18 with its last layer swapped for a real/fake decision."""
    net = models.resnet18(weights="IMAGENET1K_V1")
    net.fc = nn.Linear(net.fc.in_features, 2)   # 2 answers: real (0) or fake (1)
    return net.to(DEVICE)


# --------------------------- Looking at the score ----------------------------
@torch.no_grad()
def evaluate(net, loader):
    """Returns accuracy (% correct) and AUC (a 0-1 'how good at ranking' score)."""
    net.eval()
    all_labels, all_fakeprob, correct, total = [], [], 0, 0
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            out = net(imgs)
        prob_fake = torch.softmax(out, dim=1)[:, 1].float().cpu().numpy()
        preds = out.argmax(dim=1).cpu()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_labels.extend(labels.numpy())
        all_fakeprob.extend(prob_fake)
    acc = correct / total
    auc = roc_auc_score(all_labels, all_fakeprob) if len(set(all_labels)) > 1 else float("nan")
    return acc, auc


# -------------------------------- Training -----------------------------------
def main():
    set_seed(SEED)
    images_root = os.path.join(DATA_DIR, "images")
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    print(f"Device: {DEVICE}\nLoading photo lists:")

    train_loader = make_loader("train", images_root, train=True)
    val_loader   = make_loader("val",   images_root, train=False)
    test_loader  = make_loader("test",  images_root, train=False)
    ood_loader   = make_loader("ood_dfdc", images_root, train=False)

    net = build_model()
    loss_fn = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(net.parameters(), lr=MAX_LR, weight_decay=1e-4)
    # The learning-step size rises then falls smoothly over training.
    # IMPORTANT: this must be nudged every step (not every epoch) — that was a bug before.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=MAX_LR, steps_per_epoch=len(train_loader), epochs=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        net.train()
        running_loss, seen_correct, seen_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optim.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                out = net(imgs)
                loss = loss_fn(out, labels)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            scheduler.step()                      # <-- every step, the fix

            running_loss += loss.item() * imgs.size(0)
            seen_correct += (out.argmax(1) == labels).sum().item()
            seen_total += labels.size(0)

        train_loss = running_loss / seen_total
        train_acc = seen_correct / seen_total
        val_acc, val_auc = evaluate(net, val_loader)
        print(f"Epoch {epoch:2d}/{EPOCHS} | "
              f"study loss {train_loss:.3f}, study acc {train_acc:.3f} | "
              f"check acc {val_acc:.3f}, check AUC {val_auc:.3f}")

        # Keep only the best model, judged on the CHECK pile (never the exam).
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(net.state_dict(), MODEL_OUT)
            print(f"   saved new best (check acc {val_acc:.3f})")

    # ------- Final report: load the best model, take both exams once -------
    print("\n=== FINAL REPORT (best model) ===")
    net.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE))
    test_acc, test_auc = evaluate(net, test_loader)
    ood_acc,  ood_auc  = evaluate(net, ood_loader)
    print(f"Exam (same kind of fakes)     : acc {test_acc:.3f}, AUC {test_auc:.3f}")
    print(f"Surprise exam (DFDC faceswaps): acc {ood_acc:.3f}, AUC {ood_auc:.3f}")
    print("\nReading the AUC: 0.5 = random guessing, 1.0 = perfect.")
    print("The gap between the two exams tells us how well it really generalised.")


if __name__ == "__main__":
    main()
