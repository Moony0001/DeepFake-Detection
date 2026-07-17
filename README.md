# Does a face-forgery detector generalize to manipulations it never saw?

A leakage-controlled study of whether a deepfake detector that scores near-perfectly
in-distribution can detect manipulation types it was never trained on. It can't — and
the experiment that tried to fix it failed, which is the interesting part.

Everything below is a held-out result read from a saved notebook output cell. Each
number cites the notebook and cell it comes from, so it can be checked.

> **Citation convention.** `cell N` is the 0-indexed cell position in the `.ipynb`
> JSON (markdown and code cells both counted) — the cell whose *saved output*
> contains the number.

---

## The result

A ResNet-18 reaches **0.996 AUC in-distribution** and **0.422 AUC — worse than
chance — on held-out face-swap video it never trained on.** Training variety fixes
that specific gap (0.422 → 0.911). It does not fix the general problem: on
FaceForensics++ manipulation *families* the model never saw, it sits at chance, and
an augmentation designed to fix that moved nothing.

| # | Experiment | In-dist. GAN | Held-out face-swap (DFDC) | Unseen FF++ families (DF / F2F / NT) |
|---|---|---|---|---|
| 01 | Baseline | **0.996** | **0.422** | — |
| 02 | Variety fix | 0.996 | **0.911** | — |
| 03 | Unseen benchmark | 0.996 | 0.911 | **0.534 / 0.491 / 0.502** |
| 04 | Degradation ablation | **0.983** | 0.914 | **0.540 / 0.498 / 0.491** |

All figures are ROC-AUC. 0.5 = random guessing.

**01 — In-distribution accuracy measured almost nothing.**
Trained on GAN edits (StarGAN, FaceApp) vs. real faces, the model scores test acc
0.976 / AUC 0.996. The same model on held-out DFDC face-swap video scores acc 0.612 /
**AUC 0.422** — *below* chance, meaning it is actively anti-correlated: it is
confidently wrong. A detector can look solved and have learned a generator's
fingerprint rather than forgery.
→ `notebooks/01_baseline.ipynb` cell 8 (both numbers, one output)

**02 — Training variety closes the face-swap gap, for free.**
Mixing DFDC into training under a **strict video-level split** — 65/10/25 by source
video, so no video contributes frames to both training and test — lifts face-swap AUC
**0.422 → 0.911** while in-distribution GAN AUC **holds at 0.996**. No regression.
→ split: `notebooks/02_variety_fix.ipynb` cell 4 · result: cell 8

**03 — The wall.**
The real test: FaceForensics++ manipulation families never trained on, each scored
against a shared pool of 1,372 real faces. Deepfakes **0.534**, Face2Face **0.491**,
NeuralTextures **0.502**. That is chance. The model trained on GAN edits and DFDC
face-swaps transfers to *neither* reenactment family, nor even to a different
face-swap implementation.
→ `notebooks/03_unseen_benchmark.ipynb` cell 9

**04 — A clean negative result.**
Hypothesis: the gap is a compression/quality shortcut — the model learned "degraded ⇒
fake". Test: retrain with realistic degradation augmentation (random downscale,
Gaussian blur, JPEG re-encode at quality 30–90). The notebook states the falsifiable
prediction *before* the result.

It failed. Unseen AUC moved 0.534→**0.540**, 0.491→**0.498**, 0.502→**0.491** — noise
around chance — while in-distribution GAN AUC *fell* 0.996→**0.983**. Compression
artifacts were **not** the cause of the generalization gap.
→ `notebooks/04_degradation_ablation.ipynb` cell 9 (unseen), cell 8 (in-dist cost)

### What this does and does not show

Experiment 02's 0.42 → 0.91 is **within-family** generalization: face-swap → face-swap.
It is **not** evidence of general robustness — 03 shows the same model at chance on new
families. The honest one-line summary of this project is *"the detector does not
generalize across manipulation families, and compression is not why."*

Note that 02 and 03 are the **same trained model**: their training configurations are
identical (byte-identical 12-epoch logs, identical in-distribution and face-swap
numbers). 03 re-runs 02's setup and adds the unseen benchmark, so the four experiments
comprise three distinct trained models.

---

## Dataset and leakage controls

`src/build_dataset.py` renders **35,900 images** from four public sources to canonical
256×256 PNG with a provenance manifest.

| Source | Role | Label | Images |
|---|---|---|---|
| FFHQ | real faces | real | 15,000 |
| StarGAN | GAN edit | fake | 10,000 |
| FaceApp | GAN edit | fake | 6,000 |
| DFDC | face-swap video frames | real 1,900 / fake 3,000 | 4,900 |

Splits — **train 21,700 / val 4,650 / test 4,650 / ood_dfdc 4,900**
(`notebooks/01_baseline.ipynb` cell 4). `manifests/clean_manifest.csv` defines these
exactly, row by row.

The controls, and how each is verifiable from the committed manifest:

- **Group-aware splitting.** Splits are assigned to *groups*, never to images — image
  stem for stills, source video ID for DFDC frames (`build_dataset.py:62-63,96-122`).
  Two crops of one face, or two frames of one video, cannot straddle train and test.
  *Verify:* no `group_id` appears in more than one split (0 of 31,381).
- **25-frame-per-video cap** on DFDC, so one video cannot flood a split with
  near-duplicate frames (`build_dataset.py:38,79-87`).
  *Verify:* max frames per `group_id` is exactly 25, across 381 videos.
- **DFDC quarantined to OOD.** DFDC appears *only* in `ood_dfdc` for the baseline, so
  experiment 01's face-swap test is genuinely unseen.
  *Verify:* every `dfdc_real`/`dfdc_fake` row has `split=ood_dfdc`.
- **A 15,000-image source deliberately excluded.** CelebA is JPEG-only and real-only;
  including it would have let the model learn "JPEG ⇒ real" — a format shortcut
  instead of forgery. It is configured, then switched off with the reason recorded
  in-line (`build_dataset.py:37`: `INCLUDE_CELEBA = False  # JPEG-only-real => format shortcut`).
  *Verify:* zero `celeba` rows; every row is `orig_format=png`.
- **Honest model selection.** Checkpoint on validation accuracy only; test and OOD are
  touched exactly once, after reloading the best checkpoint
  (`src/train_baseline.py:180-183`, `186-191`).

Experiments 02–04 re-derive their own splits *from the manifest* — GAN images keep
their original split so the in-distribution exam stays comparable to the baseline,
while DFDC is re-split by video 65/10/25 (train 24,919 / val 5,071 / test_gan 4,650 /
test_faceswap 1,260 — `notebooks/02_variety_fix.ipynb` cell 4).

**The unseen benchmark.** `src/extract_ffpp.py` builds a separate 3,412-crop set from
FaceForensics++ C23 *video*: 1,372 real + Deepfakes 666 + Face2Face 690 +
NeuralTextures 684 (`manifests/ffpp_unseen_manifest.csv`). Faces are detected with a
Haar cascade, cropped with a 30% margin, resized to 256×256 to match the training
format, and sampled at evenly spaced fractions of each video (0.2→0.8) rather than
from the opening frames.

---

## Layout

```
src/          build_dataset.py, extract_ffpp.py, extract_ffpp_full.py, train_baseline.py
notebooks/    01-04, the executed lineage — in the order they ran. Outputs are kept:
              the saved cells ARE the evidence for every number above.
manifests/    clean_manifest.csv, ffpp_unseen_manifest.csv — the provenance record
experiments/  early attempt with known test-set leakage + two never-executed designs.
              Contributes no result. See experiments/README.md.
```

---

## Reproducing this

**The datasets are not in this repo**, and cannot be: they are far too large (~29 GB)
and FaceForensics++, DFDC, FFHQ, and CelebA are all license-restricted and cannot be
redistributed. The manifests are here instead — they define the exact splits, so the
dataset can be reconstructed from the original sources.

### 1. Obtain the sources

Each requires accepting its own terms. **Check the license yourself before use — most
are non-commercial / research-only.**

| Source | Where | Notes |
|---|---|---|
| FFHQ | [github.com/NVlabs/ffhq-dataset](https://github.com/NVlabs/ffhq-dataset) | CC BY-NC-SA 4.0; individual images under their own Flickr licenses |
| StarGAN | [github.com/yunjey/stargan](https://github.com/yunjey/stargan) | Code MIT; outputs derive from CelebA and inherit its non-commercial terms |
| FaceApp | proprietary consumer app | No redistribution license; outputs generated by the app |
| DFDC | [ai.meta.com/datasets/dfdc](https://ai.meta.com/datasets/dfdc/) | Research-use terms; registration required |
| FaceForensics++ | [github.com/ondyari/FaceForensics](https://github.com/ondyari/FaceForensics) | Access request / EULA required. This project used the **C23** (compressed) videos |
| CelebA | [mmlab.ie.cuhk.edu.hk/projects/CelebA.html](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | Non-commercial research only. Downloaded but **deliberately excluded** — see above |

> **Provenance caveat.** These are the canonical upstream projects. The images here
> arrived via Kaggle re-uploads, and the exact re-upload is only partly recorded: the
> archived notebook (`experiments/early_attempt_leaked_selection.ipynb` cells 1, 3)
> references `faceforensics-datset`, `dfdc-faces-of-the-train-sample`, and
> `50k-celebrity-faces-image-dataset`. The FF++ C23 re-upload is not recorded anywhere.
> A re-build from canonical upstreams will therefore be *equivalent*, not identical.
>
> Note also that the local folder `faceforensics dataset/` is misleadingly named: it
> contains **FFHQ / StarGAN / FaceApp**, not FaceForensics++. FF++ is a separate source,
> used only for the unseen benchmark.

Place them at the repo root as `faceforensics dataset/`, `dfdc face/`, `50kceleb/`,
and `FaceForensics ( C23++)/` — the paths at the top of each script.

### 2. Build

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-extract.txt

.venv/bin/python src/build_dataset.py    # -> data/clean/    35,900 PNG + manifest
.venv/bin/python src/extract_ffpp.py     # -> data/ffpp_unseen/  3,412 crops + manifest
```

Both are idempotent — re-running skips existing images.

### 3. Train

```bash
pip install -r requirements-train.txt
python src/train_baseline.py
```

**The notebooks will not run as-is off Kaggle.** All training ran on Kaggle GPU, and
every notebook hardcodes a Kaggle input path
(`/kaggle/input/datasets/siddhantbaiswar/cleaned-dataset-deepfake/...`, set in cell 2
of each). Running them elsewhere requires editing that path to point at your local
`data/clean`. `src/train_baseline.py` has the same issue in reverse: its
`DATA_DIR = "data/clean"` default is a local path, but it needs a GPU and a torch
install that the extraction venv does not have.

---

## Limitations

Stated plainly, because they bound what the numbers above mean.

- **No automated test covers the split-disjointness invariant.** Leakage control is
  the entire value proposition of `build_dataset.py`, and there are zero tests, zero
  assertions, and no CI. The disjointness claims in this README were verified by
  querying the committed manifest, but nothing *enforces* them on a rebuild. This is
  the biggest hole under the headline claim.
- **Haar-cascade extraction is frontal-biased.** `extract_ffpp.py` uses a weak, dated
  detector that drops profile and occluded faces, biasing the FF++ benchmark toward
  easy frames. Worse, the bias may differ per manipulation method, which would quietly
  confound the per-method comparison that experiments 03–04 rest on. Failures are also
  silent: a video with no detected face is skipped with no record, and the per-method
  yields differ more than they should.
- **The splits are not bit-for-bit reproducible.** `build_dataset.py` shuffles lists
  whose order comes from `os.listdir`, so a rebuild on another filesystem may not
  reproduce identical splits. **The committed manifests, not the script, are the
  authoritative record** — which is why they are in this repo.
- **No environment was recorded for training.** The runs used Kaggle's preinstalled
  stack; no versions, seeds, or hardware were captured, and no `!pip install` or
  version print exists in any notebook. `requirements-train.txt` is therefore
  unpinned. These runs cannot be reproduced exactly today.
- **No trained weights survive.** Kaggle notebooks wrote to the ephemeral
  `/kaggle/working/`. Every model here would have to be retrained to re-check a number.
- **An early attempt had test-set leakage.** `experiments/early_attempt_leaked_selection.ipynb`
  selected its checkpoint on the test set, so its 0.8226 AUC is a best-of-30-peeks
  number, not a held-out result. **It is excluded from every claim above** and retained
  only for history; its mask-supervision branch is also broken and the model underfit.
  See `experiments/README.md`. The correct pattern is `src/train_baseline.py:180-191`.
- **`extract_ffpp_full.py` builds a benchmark nothing consumes.** It produced 11,220
  crops but never wrote its manifest, and the only notebook that reads it (V6) was
  never run. It is included as authored code, not as a result.
- **Code is duplicated across notebooks** rather than importing `src/train_baseline.py`,
  which already contains the dataset, evaluation, and training-loop functions.

## What would move this forward

The sharpest unanswered question is already designed but never run
(`experiments/designed_v6_faceshifter_NOT_RUN.ipynb`): experiments 03 and 04 cannot
separate **"a new manipulation method"** from **"a new data distribution"** — the FF++
images differ from the training data in both ways at once. V6 isolates them by
training on the FF++ world while holding out the FaceShifter method entirely. It is
blocked only on the missing `ffpp_full` manifest. **That result does not exist yet and
is not claimed anywhere in this repo.**
