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
- *For Iris:* a clinical parallel, but only a partial one. Corrected 2026-12-22: the GG2 slides
  that Macenko loses go in both directions (on average 32 more below GG2 and 31 more above it,
  `docs/results/colour_conditions.md`), so the loss is not only under-grading. The critique also
  fits our test set, split per slide from the same two centres.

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
  Own arithmetic from the definition of weighted kappa: **Cohen J (1968).** Weighted kappa:
  nominal scale agreement with provision for scaled disagreement or partial credit.
  *Psychological Bulletin* 70(4):213–220, doi:10.1037/h0026256. Checked (abstract).
- The Gleason2019 challenge paper notes that unweighted and weighted (linear or quadratic) kappa
  behave differently with the number of categories, so kappa values are hard to compare across
  studies. To find: the exact reference (Foucart et al. 2021?).
- **Warrens MJ (2012).** Some paradoxical results for the quadratically weighted kappa.
  *Psychometrika*. Checked (abstract). Shows paradoxical properties of quadratic weighting and
  recommends linear weights for a single agreement index. Support for reporting more than QWK.
- No critique specific to medical grading found; the essay-scoring literature (e.g. Doewes et
  al. 2023) argues against QWK as the *only* metric. Our point does not need one: the per-grade
  tables show it directly, and the 1/25 weight explains it.

## 4. Why GG2 matters clinically

- Active surveillance is the preferred first option for GG1 without other intermediate-risk
  features; guidelines admit GG2 only in selected low-volume, low-PSA patients, and some
  authors argue against routine surveillance for GG2. So a GG2 biopsy called GG1 can move a
  patient toward surveillance, and one called GG3 or higher toward stronger treatment. Our
  normalised models make both errors more often. Checked (two 2023 reviews; see links).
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
- Searched twice (2026-12-19) for a study reporting a per-class or per-grade cost of stain
  normalisation, in general and on PANDA: none found. Normalisation papers report overall
  accuracy, AUC or kappa, or visual quality; one reports that Macenko is best on one Camelyon-17
  split and about 10 points worse on another (arXiv 2510.06592), i.e. its effect is unstable,
  but not per class. Safe wording for the paper: "to our knowledge, per-grade effects of stain
  normalisation have not been reported". Search once more (PubMed, Google Scholar) before
  submission.

**Gustafsson FK, Rantalainen M (2024).** Evaluating computational pathology foundation models for
prostate cancer grading under distribution shifts. arXiv 2410.06723 (preprint). Checked (main
text read; supplementary numbers not yet).
- PANDA, UNI and CONCH (and an ImageNet ResNet) with ABMIL, 20×; in-site QWK 0.888 (UNI-ABMIL).
  Trained on Radboud, tested on Karolinska: QWK falls to 0.247 (UNI-ABMIL). No stain
  normalisation or colour augmentation is mentioned; no per-grade results.
- Conclusion: large, varied pretraining "does not guarantee" good downstream performance under
  site shift; models are more sensitive to image shift than to label-distribution shift.
- *For Iris:* the closest published work. It shows the same cross-site collapse with other
  foundation models (our original Radboud models drop by 0.821 on Karolinska), and normalisation
  is what we add: it cut our drop to 0.275, at the cost of Radboud GG2. Other encoder, other
  folds, so compare the pattern, not the numbers.

## 6. PANDA

**Bulten et al. (2022).** Artificial intelligence for diagnosis and Gleason grading of prostate
cancer: the PANDA challenge. *Nature Medicine* 28, 154–163, doi:10.1038/s41591-021-01620-2.
Checked (abstract).
- 10,616 biopsies; algorithms reached 0.862 (US) and 0.868 (EU) agreement with uropathologists
  on external sets.
- To check in the full text: whether per-grade results are reported, and the split of the
  public data by patient (relevant to our leakage limits).

## 7. Reporting guideline: TRIPOD+AI

**Collins GS et al. (2024).** TRIPOD+AI statement: updated guidance for reporting clinical
prediction models that use regression or machine learning methods. *BMJ* 385:e078378.
Checked (checklist items quoted in published checklists).
- **23a:** report performance estimates with confidence intervals, *including for any key
  subgroups*; consider plots. Our per-grade and per-centre tables with CIs answer this.
- **23b:** if examined, report heterogeneity of performance across clusters (centres). Our
  per-centre results and the cross-centre tests answer this.
- **25:** overall interpretation, including fairness of performance across groups.
- To do before submission: fill in the full 27-item checklist for the paper.

## 8. Other pathology foundation models (for the encoder limitation)

| Model | Pretraining data | Public? |
|---|---|---|
| Hibou-B (ours) | about 1.1 M slides, HistAI, private | no |
| UNI (Chen et al. 2024, *Nat Med*) | more than 100,000 slides, MGH, BWH, GTEx | mostly no |
| CONCH (Lu et al. 2024, *Nat Med*) | about 21,000 in-house slides + 1.1 M PubMed image–caption pairs | partly |
| Virchow (Vorontsov et al. 2024, *Nat Med*) | about 1.5 M slides, 17 tissue types, private | no |
| Prov-GigaPath (Xu et al. 2024, *Nature*) | Providence health network, private; TCGA used only for testing | no |
| Phikon (Filiot et al. 2023) | 6,093 TCGA slides | yes |

Checked from search summaries and Gustafsson & Rantalainen; confirm each in its own paper.
- *For Iris:* most leading encoders share our limit (private pretraining data), so it is a field
  problem, not ours alone. If a reviewer asks, an encoder with public data (Phikon, TCGA) could
  be compared; TCGA includes prostate slides, so check it does not include PANDA's centres.
- **Neidlinger P et al. (2025).** Benchmarking foundation models as feature extractors for
  weakly supervised computational pathology. *Nature Biomedical Engineering*,
  doi:10.1038/s41551-025-01516-3; arXiv 2408.15823. Checked (abstract). 19 models, 13 cohorts:
  CONCH best overall, Virchow2 close; data diversity mattered more than data volume. Hibou's
  place in it to check.

## Still to do

- Read the full texts of the papers we will quote numbers from (Oakden-Rayner, D'Amour, Tellez,
  Bulten, Gustafsson).
- Cite the prostate guideline itself (EAU or NCCN) for section 4.
- One more search for per-grade effects of stain normalisation before submission.
- Fill in the TRIPOD+AI checklist.
