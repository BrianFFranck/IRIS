# Locked test set: evaluation protocol (DRAFT)

Status: **draft, not yet frozen.** Written before the test set is opened. Once frozen, this file is
committed together with the lock file of step 3 below, and nothing in it changes afterwards; any
analysis not listed here is reported as post hoc. Open choices would be marked **[DECIDE]**; none are left.

## 1. The test set

1,593 PANDA slides (15% of the 10,615 usable PANDA training slides), set aside before any
experiment, stratified by centre and ISUP grade (seed 42, `kaggle/splits/test_split.csv`). No test
slide, label or mask has been read during development. Expected size, estimated from the
development proportions (the split is stratified; the test labels themselves are not read):
about 775 Radboud and 818 Karolinska slides, about 101 GG2 slides per centre.

## 2. What is evaluated

**Primary model:** original colours, Hibou-B features at 20×, gated attention MIL, cross-entropy,
30 epochs, best epoch per fold by validation QWK. Chosen (2026-12-10): **original colours.**
Reason: the test set comes from the same two centres as the training slides, so the strength of
normalisation (new centres) is not tested there, while its cost is (Radboud GG2, seed repeats of
2026-12-06); original colours is also the best condition on PAR.

**Ensemble:** the 15 models of the 3 training seeds (42, 1, 2) × 5 folds; a slide's grade is the
most likely grade of the averaged softmax probabilities. Reason: one training seed can move GG2
detection by up to about 60 slides (2026-12-06, 2026-12-07), so a single seed's result depends on
luck; averaging three seeds reduces that (chosen 2026-12-10). Each seed's own 5-model ensemble is
also reported separately, to show how far the seeds land apart on the test slides.

**Grading:** the frozen fragment rule (`iris.data.tiling.tiles_to_grade`, methods section 2).
Grading from all tiles is reported as a secondary result.

**Secondary models (planned now, so that testing them is not a fishing trip):**
- Macenko normalisation, 3 seeds × 5 folds, graded on Macenko-normalised test features.
- Stain augmentation and normalisation + augmentation, 3 seeds × 5 folds each,
  reported descriptively only.
- Cross-centre models (experiment C: trained on one centre, 3 seeds × 5 folds; one seed until
  2026-12-22, changed before the freeze because single seeds had misled), original and Macenko,
  graded on the other centre's test slides and on their own centre's test slides.

## 3. Order of the steps (each step committed before the next one starts)

1. Freeze this protocol (no [DECIDE] left).
2. All planned training runs finished and checked.
3. **Lock file:** the git commit of the code, and the SHA-256 of this protocol and of every model
   weight file (`best.pt`) used above, committed to the repository.
4. Tile the test slides and compute their features (original and Macenko), with the frozen
   settings. Tiling and features never read the labels.
5. Grade the test slides with every model above, and compute each test slide's twin in
   development (section 5, leakage check). The prediction files and the twin list are written
   from the slide images only, then hashed and committed **before** any label is read.
6. One evaluation script reads the test labels and the committed predictions and computes
   everything in sections 4 and 5. It is run once; its output is committed as it comes out.
7. Report every result below, whether it supports the hypotheses or not.

No model, threshold, tile rule or setting is changed after step 5. If a bug is found after step 6,
the fix and both results are reported.

## 4. Primary results (primary model)

On all test slides and per centre:
- **QWK**, with a bootstrap 95% CI (2,000 resamples over slides, seed 42).
- **Confusion matrix** (reference grade × Iris grade), and for each grade group: sensitivity
  (Wilson 95% CI) and precision.
- **GG1/GG2 boundary:** GG2 slides called GG2, GG1 slides called GG2, GG2 slides called GG1.
- **Far off:** slides graded 3 or more grade groups from the reference.

**Success criterion (the development results hold on unseen slides):** test QWK no more than
0.03 below the development value, overall and in each centre, using the mean of the 3 seeds in
5-fold cross-validation: overall at least **0.855** (development 0.885), Radboud at least
**0.821** (0.851), Karolinska at least **0.868** (0.898). Point estimates; the CIs are reported
with them. Development GG2 sensitivity, for comparison (not a criterion): Radboud 64.4%,
Karolinska 46.7%.

## 5. Confirmatory questions (secondary, each with its own criterion)

**Q2. Does stain normalisation lose Radboud GG2 while QWK stays the same?** (development: about
63 of 574 slides, 11 percentage points, with QWK almost unchanged)
Macenko ensemble against the primary model on the same slides: change in Radboud GG2 sensitivity
with a paired bootstrap 95% CI, and the exact McNemar test. **Confirmed if** the whole CI is below
zero. The QWK change (paired bootstrap 95% CI) is reported next to it: "QWK hides the loss" holds
if that CI lies within ±0.03. Power is limited: with about 101 Radboud GG2 test slides, an 11-point
loss is about 11 slides, so the CI may include zero even if the loss is real. A non-confirmation
does not refute the development finding; it is reported as such.

**Q3. Does normalisation keep its cross-centre gain?** (development, mean of 3 seeds: QWK drop
−0.209 → −0.099 testing on Radboud, −0.820 → −0.275 testing on Karolinska)
On each centre's test slides: drop = QWK of the other centre's models − QWK of the own centre's
models, each the average of its 15 models (3 seeds × 5 folds). Each seed is also reported on its
own. **Confirmed if** the Macenko drop is smaller than the original drop in both directions,
with the paired bootstrap 95% CI of the difference excluding zero in both.

Everything else (augmentation, normalisation + augmentation, per-grade changes other than those
above) is descriptive.

**Descriptive: does patient leakage lift the test result?** (added 2026-12-19; the test set was
split per slide, so a test slide's patient may have other slides in development)
- *Twin:* each test slide's most similar development slide of the same centre, by the method of
  the development leakage check (methods section 7): mean of the original-colour Hibou-B tile
  features, standardised with that centre's development mean and spread, unit length, cosine
  similarity. Computed in step 5 from the images only and committed with the predictions.
- *Close twin:* similarity at or above the development cut (Radboud 0.960, Karolinska 0.914).
- *Reported per centre:* the number of test slides with a close twin; QWK of the primary model on
  slides with and without a close twin; and the exact-grade accuracy difference within the same
  grade (close minus rest, weighted by the close-twin slides' grade mix), with a bootstrap 95% CI.
- *Reading, fixed now:* if the within-grade difference has a CI above zero, part of the test
  result comes from patients the model has seen, and the QWK on slides without a close twin is
  reported next to the main QWK as the estimate less affected by leakage. No success criterion
  depends on this analysis. Dissimilar biopsies of a known patient are not caught (methods
  section 11), so a null result does not rule leakage out.

## 6. Limits to state with the results

- **Same patient in development and test.** PANDA has no patient IDs and the split is per slide,
  so a patient's slides can be on both sides. The development check (grouped folds, 2026-11-23)
  changed QWK by −0.005, so the effect is expected to be small, but it cannot be excluded. The
  test-set twin analysis (section 5) measures it directly for look-alike slides.
- **Same two centres.** The test set measures performance on new slides from Radboud and
  Karolinska, not on new centres; cross-centre and external results (PAR, PBGG) answer that.
- **Encoder pretraining data.** Hibou-B's pretraining data are private; an overlap with PANDA
  images cannot be checked (methods section 3).
- **Model selection on development data.** The best epoch per fold was chosen on the validation
  fold; the test set is untouched by that choice, which is why its numbers are the ones reported.
