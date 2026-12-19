# Literature notes (working)

Reading notes for the paper's framing. "Checked" means the abstract or an official summary was
read; the full text still has to be read before a number from it is quoted.

## 1. Hidden stratification: a good overall score can hide a group that got worse

**Oakden-Rayner, Dunnmon, Carneiro, Ré (2020).** Hidden stratification causes clinically
meaningful failures in machine learning for medical imaging. *ACM CHIL 2020*,
doi:10.1145/3368555.3384468; arXiv 1909.12475. Checked (abstract).
- Defines *hidden stratification*: unrecognised subsets of a dataset that change training,
  measured performance and clinical outcomes. Reports gaps of more than 20% on clinically
  important subsets that the overall score did not show.
- The weak subsets tend to be rare, have poor labels, or subtle features.
- Recommends checking for it as a routine part of evaluation (schema completion, error
  auditing, algorithmic detection).
- *For Iris:* our Macenko result is this pattern in a known subgroup. QWK barely moved
  (0.849 → 0.839–0.845 on Radboud) while Radboud GG2 lost about 63 of 574 slides. Our per-grade
  tables are "schema completion" in their terms.

**Sohoni, Dunnmon, Angus, Gu, Ré (2020).** No subclass left behind: fine-grained robustness in
coarse-grained classification problems. *NeurIPS 2020*; arXiv 2011.12945. Checked (abstract).
- Models trained on coarse labels perform unevenly across unlabelled subclasses; they find
  subclasses by clustering features (GEORGE) and train for the worst one.
- *For Iris:* background only. Our subgroups (grade × centre) are labelled, so we can measure
  them directly.

**Seyyed-Kalantari et al. (2021).** Underdiagnosis bias of artificial intelligence algorithms
applied to chest radiographs in under-served patient populations. *Nature Medicine* 27,
2176–2182, doi:10.1038/s41591-021-01595-0. Checked (abstract and Matters Arising).
- Classifiers with good overall performance more often called sick patients "healthy" in
  under-served groups.
- Matters Arising (Bernhardt, Jones, Glocker 2022) points out that test data split at random
  carry the same bias as training data, which makes disparities hard to interpret.
- *For Iris:* the closest clinical analogue: our loss is a GG2 slide called GG1, which is an
  under-grading, not a random error. The critique also fits our test set, split per slide from
  the same two centres.

## 2. Training randomness changes subgroup results while the overall score stays the same

**D'Amour et al. (2022).** Underspecification presents challenges for credibility in modern
machine learning. *JMLR* 23(226):1–61; arXiv 2011.03395. Checked (Google Research summary).
- Models that differ only in random seed score almost the same on held-out data but differ
  under shift and across subgroups; in a dermatology model, subgroup performance varied by
  seed while overall performance was stable.
- *For Iris:* exactly our seed finding. QWK varied by at most 0.012 within a condition and centre,
  while Radboud GG2 varied by up to 63 slides (Macenko 282–345). This is the citation for why
  per-grade claims need several seeds and why the final model averages 3 seeds.

## 3. Why QWK hides a GG1/GG2 shift (the mechanism)

- QWK weights a disagreement by the squared distance between grades: with 6 grades, the weight is
  (i − j)² / 25. A one-step error (GG2 called GG1) costs 1/25 = 0.04 of a five-step error
  (benign called GG5). So moving many slides across one boundary barely changes QWK.
  Own arithmetic from the definition; cite a kappa reference (e.g. Cohen 1968) for it.
- The Gleason2019 challenge paper notes that unweighted and weighted (linear or quadratic) kappa
  behave differently with the number of categories, so kappa values are hard to compare across
  studies. To find: the exact reference (Foucart et al. 2021?).
- To find: a methods paper that criticises QWK as the only metric for ordinal medical grading.

## 4. Why GG2 matters clinically

- Active surveillance is the preferred first option for GG1 without other intermediate-risk
  features; guidelines admit GG2 only in selected low-volume, low-PSA patients, and some
  authors argue against routine surveillance for GG2. So a GG2 biopsy called GG1 can move a
  patient toward surveillance. Checked (two 2023 reviews; see links).
- To do: cite the guideline itself (EAU or NCCN, current version) rather than reviews.

## 5. Stain normalisation and augmentation

**Tellez et al. (2019).** Quantifying the effects of data augmentation and stain color
normalization in convolutional neural networks for computational pathology. *Medical Image
Analysis* 58:101544, doi:10.1016/j.media.2019.101544; arXiv 1902.06543. Checked (abstract and
conclusion).
- Four tasks, nine centres. HSV or HED colour augmentation should always be used; leaving out
  normalisation cost little. Augmentation plus a network-based normalisation was most robust.
- *For Iris:* agrees with our result that augmentation costs nothing on PANDA. They report
  overall metrics, not per-grade ones, so a per-subgroup cost of normalisation like ours would
  not have been visible there.
- Not yet found: a study reporting a per-class or per-grade cost of stain normalisation. If
  none exists, that is a gap our paper fills; search further before claiming it.

## 6. PANDA

**Bulten et al. (2022).** Artificial intelligence for diagnosis and Gleason grading of prostate
cancer: the PANDA challenge. *Nature Medicine* 28, 154–163, doi:10.1038/s41591-021-01620-2.
Checked (abstract).
- 10,616 biopsies; algorithms reached 0.862 (US) and 0.868 (EU) agreement with uropathologists
  on external sets.
- To check in the full text: whether per-grade results are reported, and the split of the
  public data by patient (relevant to our leakage limits).

## Still to do

- Reporting guideline: TRIPOD+AI (Collins et al., *BMJ* 2024;385:e078378). Item 23b asks for
  heterogeneity of performance across clusters such as centres, if examined. Read the full
  checklist and map our report onto it.
- A kappa/QWK reference for section 3.
- Other pathology foundation models (UNI, Virchow, CONCH, Prov-GigaPath) and their pretraining
  data, for the encoder limitation.
