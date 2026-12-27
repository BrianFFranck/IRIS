# Methods (draft)

Working draft of the Methods section, written from the code and `experiments.md`. Every number
here must match a logged run; `[ref]` marks a citation to add, `[TBD]` a result still to come.

## 1. Data

**Development data.** We used the training set of the PANDA challenge (Prostate cANcer graDe
Assessment) [ref], 10,616 H&E-stained prostate core-needle biopsy whole-slide images (WSIs) from
two centres: Radboud University Medical Center (Nijmegen, the Netherlands) and Karolinska
Institutet (Stockholm, Sweden). Each slide has one ISUP grade group (0 = benign, 1 to 5). One
slide whose Gleason score (4+3) contradicts its ISUP grade (2) was removed.

**Locked test set.** Before any experiment, 15% of the slides (1,593) were set aside as a test
set, stratified by centre and ISUP grade (seed 42). These slides were never read during
development; all results below are on the remaining 9,022 development slides (Radboud 4,386,
Karolinska 4,636). One development slide yielded no tissue tiles and has no features, so
analyses use 9,021 slides.

**Cross-validation.** The development slides were split into 5 folds, stratified by centre and
ISUP grade (seed 42). Every model is trained 5 times, each time validated on the fold it did not
train on, so every development slide receives exactly one out-of-fold prediction.

**External data.** [Section 9.]

## 2. Tissue detection and tiling

Tissue was detected on the lowest-resolution level of each slide (about 8 µm per pixel) using
the HSV saturation channel: pure-white padding (mean RGB ≥ 250) and pen ink (green or blue hue,
or dark grey) were excluded, an Otsu threshold was computed on the remaining pixels and capped at
0.08 so that pale tissue is kept, and the mask was cleaned with a morphological closing (disk of
radius 2), opening (radius 1) and removal of objects under 64 pixels.

Slides were cut into a non-overlapping grid of 256 × 256-pixel tiles at full resolution
(level 0: 0.486 µm/px for Radboud, 0.503 µm/px for Karolinska, about 20× magnification; each
tile covers about 128 × 128 µm). A tile was kept if at least 25% of it was tissue. Only tile
coordinates were stored; pixels were read on the fly. An earlier configuration at about 5×
(level 1) was used for initial experiments.

**Small fragments left out at grading.** Before a slide is graded, tiles belonging to small
tissue fragments are left out: tiles are grouped by 8-neighbour connectivity on the tile grid,
and groups of fewer than 20 tiles (about 0.3 mm² of tissue) are dropped; whole cores keep all
their tiles, edges included. A slide left with fewer than 20 tiles keeps all of them. The models
were trained on all tiles; the rule applies only when grading. It was introduced after the first
external test (section 9) and fixed before any data that confirm it were seen; the threshold of
20 tiles was chosen from tile counts alone, before any grade was computed, and no other value
was tried. On development slides, fragments are rare (1.0% of a slide's tiles on average and a
median of two tile groups per slide, in the 2,997 slides checked).

## 3. Tile features

Each tile was encoded by a frozen encoder; no encoder was fine-tuned.
- **Hibou-B** [ref] (HistAI; ViT-B/14 with 4 register tokens, self-supervised DINOv2 training on
  pathology images; Apache 2.0 licence): tiles resized from 256 to 224 pixels, normalised with
  the encoder's own mean and standard deviation, and represented by the normalised CLS token
  (768 numbers). Main encoder. **Pretraining data and overlap with PANDA:** Hibou-B was
  pretrained by its authors on a proprietary dataset of 936,441 H&E and 202,464 non-H&E slides
  from 306,400 cases (human tissue of various sites, veterinary biopsies, 2,676 cytology slides;
  512 million tiles for Hibou-B) [ref, section 3.1]. The authors state that the models "were
  trained exclusively on a private dataset" [ref, section 4]; no public dataset is named as a
  source, prostate tissue is not mentioned, and PANDA is not among their benchmarks. The
  institutions, countries and scanners are not reported and the data are not released, so an
  overlap with the PANDA slides (Radboud, Karolinska) cannot be checked directly; it rests on the
  authors' statement. Any overlap would concern images only, not grades: the pretraining is
  self-supervised and uses no labels.
- **ResNet-50** [ref] (ImageNet weights, truncated after the third block, global average pooling;
  1,024 numbers): baseline.

Features were computed in half precision on a GPU and stored as float16.

## 4. Slide-level model

Each slide is a bag of tile features with one ISUP label (multiple-instance learning). We used
gated attention MIL [ref Ilse 2018; the single-branch form of CLAM, ref Lu 2021]:
each tile feature is compressed by a linear layer with ReLU and dropout (0.25) to 256 numbers;
a gated attention branch (tanh and sigmoid branches of size 128, multiplied, then a linear
layer) gives one score per tile; a softmax over the tiles turns the scores into attention
weights that sum to 1; the slide embedding is the attention-weighted sum of the compressed tile
features; a linear layer gives 6 class scores (ISUP 0 to 5).

**Training.** Cross-entropy loss, AdamW (learning rate 2 × 10⁻⁴, weight decay 10⁻⁵), cosine
learning-rate decay over 30 epochs, one slide per batch, all tiles of a slide used. The four
colour conditions (section 5) were trained with three seeds (42, 1 and 2); every other experiment
used seed 42 only. In the seed-42 runs, the start weights of the first model of each run (fold 0;
in experiment C, the Radboud model of fold 0) were not seeded, so that model cannot be reproduced
exactly; corrected on 2026-12-27, after all runs reported here. In each fold, the epoch with the highest validation QWK was kept (see the note in
section 11). Training ran on one NVIDIA Tesla T4 (Kaggle), about 2 h for 5 folds.

## 5. Colour handling

The two centres stain and scan differently (Karolinska slides look more purple, Radboud slides
paler pink). Four colour conditions were compared (3 training seeds each: 42, 1, 2): original
colours, Macenko stain normalisation, stain augmentation, and normalisation + augmentation
("both"), plus an earlier per-centre feature rescaling check.

**Per-centre feature rescaling.** Each centre's tile features were standardised with that
centre's own mean and standard deviation over all its development tiles (no labels used).

**Stain normalisation (Macenko) [ref Macenko 2009].** For each slide, the stain matrix was
estimated once from 16 evenly spaced tissue tiles (pen ink removed): optical density with
I₀ = 240, pixels with optical density below 0.15 in any channel discarded, the plane of the two
largest eigenvectors, the 1st and 99th percentiles of the angle in that plane as the two stain
vectors, and the 99th percentile of the stain concentrations as the stain strengths. Every tile
was then repainted to a fixed reference stain matrix and reference strengths. Safeguard: when either estimated stain vector had a cosine similarity below 0.95 to the reference,
the reference stain vectors were kept and only the strengths were fitted. This fallback was used on
7.0% of Radboud and 0.9% of Karolinska development slides; in a check of all 2,997 local development
slides, 105 of the 109 fallbacks failed on the eosin vector only, 3 on haematoxylin only and 1 on
both (0 slides showed the Macenko `arctan2` ±π angle wraparound).

**Stain augmentation [ref Tellez 2018, 2019].** Each slide was given one random recolouring:
the tile pixels were converted to haematoxylin, eosin and residual amounts with the fixed
Ruifrok–Johnston stain matrix [ref], the haematoxylin and eosin amounts were multiplied by
per-slide factors drawn log-uniformly from [1/1.4, 1.4] and [1/2, 2], and converted back to RGB.
The ranges were chosen from the measured difference between the centres (150 slides per centre:
the median Karolinska slide has 1.15 times the haematoxylin and 2.0 times the eosin of the
median Radboud slide). Recoloured tile features were extracted once; during training each slide
was read with its original or its recoloured features with probability 0.5. Validation and test
slides always kept their original colours. *Limitation:* features are extracted before training, so
the colours cannot be drawn anew in every epoch. Several recoloured copies per slide would have been
possible; one was used to limit computing time. The model therefore sees only two colour versions of
each slide, which is weaker than usual stain augmentation.

**Normalisation + augmentation ("both").** Each tile was first Macenko-normalised, then given
the same per-slide random recolouring as stain augmentation. During training, each slide was read
either normalised or normalised-then-recoloured (p = 0.5); validation and test slides were
Macenko-normalised only.

## 6. Generalisation across centres (experiment C)

For each centre and each fold k, one model was trained on that centre's slides outside fold k,
with the epoch chosen on the same centre's fold k. For a test centre B and fold k, the
**within-centre** prediction comes from the model trained on B, and the **cross-centre**
prediction from the model trained on the other centre, both on the same slides of B's fold k.
The two centres share no patients, so the cross-centre test has no patient leakage. Predictions
were pooled over folds; the drop is QWK(cross) − QWK(within) on the same slides, with a paired
bootstrap 95% CI. With Hibou-B features, the design was run for the four colour conditions of
section 5 with three training seeds each. A gain over the original colours counted as real if all
three drops were smaller than all three original drops and the mean drops differed by at least 0.05
QWK (rules written before the repeats). It was also run with one seed each for ResNet-50 features,
for per-centre rescaling, and for per-centre rescaling on top of stain normalisation (a different
combination from the condition "both", which is normalisation + augmentation).

## 7. Patient leakage check

PANDA provides no patient identifiers and several biopsies may come from the same patient, so
slide-level folds may place one patient's biopsies on both sides of a split.

**Step A.** Each slide was summarised by the mean of its Hibou-B tile features, standardised per
centre and scaled to unit length. A slide's twin is the most similar slide (cosine similarity) of
the same centre in the other folds; a close twin is in the top 10% of twin similarity of its
centre (Radboud ≥ 0.960, Karolinska ≥ 0.914). Exact-grade accuracy of the out-of-fold
predictions was compared between slides with and without a close twin within each ISUP grade,
weighted by the close-twin group's grade mix, with a bootstrap 95% CI (1,000 resamples).

**Step B.** Slides of the same centre at or above the close-twin similarity were linked, and
connected groups (single linkage) were kept within one fold (StratifiedGroupKFold, 5 folds,
stratified by centre and grade, seed 42). The Hibou-B model was retrained with these grouped
folds and compared with the original folds on the same slides (paired bootstrap 95% CI). This is an
estimate of the leakage effect, not a bound: grouping also keeps together similar-looking slides of
different patients, which overstates it, and misses dissimilar slides of one patient, which
understates it (section 11).

## 8. Attention analysis

On Radboud ISUP 2 development slides with a label mask, each slide was scored by its own
out-of-fold model. A tile contained Gleason pattern 4 if more than 5% of its pixels were pattern
4 in the mask. Enrichment = share of attention on those tiles ÷ share of tiles that are those
tiles (1 = no preference). Slides without such a tile were skipped. Encoders were compared on
the same slides and tiles (paired). Note: Radboud masks were generated semi-automatically [ref].

## 9. External validation

**PAR** [ref Scientific Data 2026; BioImage Archive S-BIAD2323, CC BY 4.0]: 339 core-needle
biopsy slides from 185 patients (Erbil, Iraq), each scanned on three scanners; slide-level
Gleason and ISUP grades from three pathologists graded independently (pathologist 1: 339 slides,
pathologist 2: 337, pathologist 3: 59). We used the Grundium scans (0.2506 µm/px, 40×).

**PBGG** [ref Tolkach 2023; CC BY-NC-SA 4.0]: two sets of 50 biopsy cores from two institutions
(PBGG-1, UKK; PBGG-2, WNS), each with 10 cores per grade group 1 to 5 (majority vote), graded by
10 and 11 pathologists; Hamamatsu S360, 0.2305 µm/px, stored as pyramidal OME-TIFF with JPEG 2000
tiles. OpenSlide cannot read this format, so these slides are read with tifffile and zarr through
an adapter with the same interface (`iris/data/tiling.py`, `OmeTiffSlide`). [Grades requested; TBD.]

**Matching the magnification.** External slides were tiled by physical size rather than pyramid
level: tiles covering the same 128 µm as a PANDA tile (target 0.5 µm/px; 511 pixels on a
0.25 µm/px slide) were read at the sharpest level not finer than needed and downsampled to
256 pixels (box filter). The tissue mask was computed at the pyramid level closest to 8 µm/px.
On PANDA slides this procedure gives tile counts within 5% of the original tiling.

**Grading.** External slides were graded by the five PANDA fold models as an ensemble (softmax
probabilities averaged, most likely grade taken). External data were never used for training or
model selection. Slides were downloaded, processed and deleted one at a time; each download was
checked against the file size announced by the server. Five PAR downloads were truncated in a first
run, before this check existed; they were downloaded again and their features computed on a laptop
CPU instead of a GPU (on a control slide, the features of the two agreed up to float16 rounding and
gave the same grade), so all 339 PAR slides were graded.

**Reference and success criterion (PAR).** Iris was compared with each pathologist separately;
the agreement between pathologists 1 and 2 (QWK 0.81) served as the human benchmark. The
pre-specified criterion was QWK of at least 0.81 against each of pathologists 1 and 2, and fewer
than 10% of the slides both call benign graded ISUP 3 or higher. Four models were compared on the
same slides, one training seed (42) each: the original-colour and stain-augmented models on original
features, and the stain-normalised and normalisation + augmentation ("both") models on Macenko
features. The first three were judged with this criterion; "both" was trained later and is reported
only. On PAR, 335 of the 339 slides (98.8%) triggered the Macenko fallback to the reference stain
vectors, so "Macenko" there almost only rescaled stain strengths rather than fitting each slide's
own stain colours.

**Analysis of over-grading.** After the first PAR analysis, the same models graded the same
slides from subsets of their tiles, with no retraining: (A) 500 random tiles (10 draws,
probabilities averaged; slides with 500 tiles or fewer kept all); (B) interior tiles only (all 8
neighbouring grid positions also hold tissue tiles); (C) small fragments left out (section 2).
Each subset was also applied to all PANDA development slides, graded out-of-fold, to check that
it does not harm the development results (pre-specified: in each centre the whole 95% CI of the
QWK change above −0.03 and at most 20 fewer GG2 slides detected). Because PAR informed the choice
of subset, PAR results with the adopted rule (C) are exploratory; confirmation requires data not
used in the choice (PBGG and the locked test set).

## 10. Statistics

- **QWK** (Cohen's kappa with quadratic weights) is the primary metric, as in PANDA.
- **GG1 vs GG2 boundary:** GG2 slides called GG2 (sensitivity for GG2), GG1 slides called GG2,
  GG2 slides called GG1.
- **Confidence intervals:** percentile bootstrap over slides, 2,000 resamples (seed 42) unless
  stated; paired (the same resampled slides for both models) when two models are compared.
- **Paired counts:** exact McNemar test (binomial test on the slides where two models disagree).
- **Decision rules:** before every experiment, a decision rule and a prediction were written
  down and committed (`experiments.md`); results are reported against them, including failures.
- **Run-to-run variation:** the four colour conditions were trained with three seeds (42, 1, 2). A
  change in the number of slides detected in a grade group counted as real if all three runs of a
  condition were below (or above) all three original runs and the means differed by at least 20
  slides. The 20 was an assumed size of training luck, fixed on 2026-11-26 before any seed repeat;
  the "no more than 20 fewer" of the no-harm criteria is the same number. In the first repeat the
  original model's GG2 count then moved by 3 slides (Radboud) and 13 (Karolinska).
- Software: Python, PyTorch, OpenSlide, scikit-learn, scikit-image, Hugging Face transformers.

## 11. Notes for the final version (to resolve, not for the paper as written)

- **Optimistic cross-validation numbers.** The epoch kept in each fold is the one with the best
  validation QWK, and the reported QWK is measured on that same validation fold, so the
  cross-validation QWK is slightly optimistic. All comparisons share this bias, so differences
  between models are fair, but the absolute number must come from the locked test set (or from
  a fixed number of epochs / an inner validation split). Decide before unlocking the test set.
  Measured 2026-11-26: best-epoch vs last-epoch validation QWK differ by 0.003 to 0.007 (Hibou-B
  0.884 vs 0.877), so the bias is small and the comparisons hold.
- **Training randomness.** The four colour conditions were each trained with 3 seeds (42, 1, 2).
  QWK moves little between seeds (at most 0.012 within a condition and centre), but per-grade
  counts move a lot: Radboud GG2 caught ranged 282–345 for Macenko and 315–370 for "both".
  Single runs misled three times (Macenko, "both", augmentation), so per-grade claims are made
  only from the 3-seed rules, and the final model averages the 3 seeds (test protocol). About 50
  GG2 slides switch answer each way between seeds, so single-slide answers near the GG1/GG2
  boundary are not stable. Experiments before the colour study (encoders, loss, fragments) have
  one seed each, so their per-grade differences are reported as single runs.
- **Patients (limits of the leakage check, section 7).** PANDA has no patient identifiers, so
  slide similarity stands in for patient identity. What the check does and does not show:
  - *What it catches:* leakage through biopsies that look alike (twin similarity in the top 10%
    of their centre). This is where leakage should help most, and grouping those slides cost
    only −0.005 QWK (Radboud −0.007, CI includes 0).
  - *What it misses:* biopsies of one patient that look different (another core, another grade,
    benign next to tumour) fall below the cut and stay split across folds. Cues shared by one
    patient's slides that the mean tile feature does not capture are missed too.
  - *Not a clean bound either way:* grouping also joins similar slides of different patients
    (same staining batch or scanner), which overstates the leakage effect, while the missed
    dissimilar biopsies understate it.
  - *Arbitrary cut:* the top-10% cut was fixed before the run; other cuts were not tried. Single
    linkage chained 135 Karolinska slides into one group, so the grouped folds are less balanced.
  - *One run per fold setup:* the original model's QWK moves by at most 0.007 between seeds,
    so the QWK conclusion holds, but per-grade differences between the two setups (GG2 called
    GG2 637 → 626) are within seed variation and cannot be read from this check.
  - *Leakage is real for a few slides:* Radboud slides in a twin group lost about 0.07 accuracy
    once their twins were kept out, but they are 13% of Radboud slides. Comparisons between our
    own models are unaffected, since every model used the same folds.
  - *The test set has the same problem:* it was split per slide, so its patients may also have
    slides in development, and its QWK means "new slides", not "new patients". Evidence free of
    patient leakage comes only from the cross-centre tests (the centres share no patients) and
    the external sets (PAR, PBGG).
- **Encoder pretraining overlap (checked 2026-12-07).** Hibou-B's pretraining data are private;
  the paper (arXiv 2406.05074, v1 and v2, section 3.1 and section 4) names no public source and
  describes no check against benchmark data, so "no PANDA slides in pretraining" is the authors'
  statement, not something we verified. Options: ask HistAI directly whether Radboud or
  Karolinska slides are in the data, and report this limit plainly. Comparisons between our own
  models (colour conditions, seeds) are not affected: they all share the same frozen encoder.
  An encoder with public pretraining data could be compared if a reviewer asks.
- **Two centres in development.** PAR showed that this matters (Iris fails the pre-specified
  external criterion). The fragment rule was chosen with PAR in view; confirm it on PBGG [TBD]
  and on the locked test set before reporting it as validated.
- **Trained on all tiles, graded without fragments.** On PANDA this mismatch changes nothing
  measurable (no GG2 slide changed its answer); retraining without fragments is an option if a
  reviewer asks.
- Citations still to add: PANDA, Hibou-B, ResNet, Ilse 2018, CLAM, Macenko, Ruifrok–Johnston,
  Tellez, PAR, PBGG (Tolkach 2023), the Radboud mask paper.
