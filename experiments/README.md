# experiments/ — not part of the result

Nothing in this folder contributes a number to the project's README. It is kept
for history. Read `../README.md` for the actual, held-out results.

## `early_attempt_leaked_selection.ipynb`

An early attempt (originally `theworkingversion.ipynb`), on a separately-built
dataset. **Its headline 0.8226 AUC is invalid: the model was selected on the test
set.** Cell 18 computes test AUC every epoch and checkpoints the best one — cell 19's
log reads `Saved best AUC model at epoch 30 (test AUC: 0.8226)`. That makes 0.8226 a
best-of-30-peeks number, not a held-out result, and it is not comparable to the
0.996 baseline (different dataset build, split, and image size).

Two further known defects, for the record:

- **The mask branch never learned.** Its targets are Haar face *bounding boxes*, not
  manipulation regions, and reals get an all-zero mask — so the target is a
  deterministic function of the label. The image and mask transforms also disagree
  geometrically (the image gets rotation/affine/crop; the mask only gets a resize).
  The evidence agrees: mask loss sits at ~0.60 for all 30 epochs and val IoU freezes
  at 0.2064 (cell 19).
- **The model is underfit.** Final train accuracy 0.6463 vs val 0.7641 (cell 19,
  epoch 30) — training accuracy *below* validation, still climbing at the last epoch.
  It never converged; the run hit `MAX_EPOCHS`.

The correct pattern — select on validation, touch test exactly once — is in
`../src/train_baseline.py:180-191`, and is what the `notebooks/` lineage uses.

## `designed_v5_effnet_NOT_RUN.ipynb` / `designed_v6_faceshifter_NOT_RUN.ipynb`

Complete, coherent experiment designs that **were never executed**. Both have zero
output cells and no executed counterpart. They produced no results and no claim in
the README depends on them.

- **V5** swaps in EfficientNet-B4 to compare backbones. Never run, so the comparison
  was written, not made.
- **V6** is the sharpest question the project builds toward: it separates "a new
  manipulation *method*" from "a new data *distribution*" by training on the
  FaceForensics++ world while holding out the FaceShifter method entirely. It is
  blocked — it reads `ffpp_full/manifest.csv`, which does not exist even though the
  11,220 crops it indexes are built. Its `BACKBONE = "effnet_b4"` was also chosen on
  V5's verdict, which never arrived.

**The FaceShifter result does not exist.** Do not describe it in any tense but
conditional.
