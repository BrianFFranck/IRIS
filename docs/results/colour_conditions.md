# Colour study: final results

Written by `scripts/21_colour_results.py`; do not edit by hand. Development slides, 5-fold out-of-fold
predictions, three training seeds (42 / 1 / 2) per condition. The locked test set is not used.

## Slides caught per grade group

Each cell: the three seeds, then the mean and its change from original in percentage points (pp).
**↓ / ↑** = all three runs below / above all three original runs. **†** = this comparison with original had a
decision rule written before the repeats (rule met: Macenko GG2 and GG5 on Radboud; not met: the others).
Without † the arrow is descriptive only: 10% of such comparisons separate by chance.

**Radboud**

| Grade (slides) | Original | Macenko | Augmentation | Both |
|---|---|---|---|---|
| Benign (822) | 755 / 754 / 755<br>755 | 751 / 755 / 760<br>755 (+0.1 pp) | 733 / 759 / 744<br>745 (-1.1 pp)† | 754 / 762 / 741<br>752 (-0.3 pp) |
| GG1 (724) | 490 / 511 / 498<br>500 | 491 / 498 / 523<br>504 (+0.6 pp) | 506 / 536 / 527<br>523 (+3.2 pp) | 494 / 493 / 493<br>493 (-0.9 pp) |
| GG2 (574) | 374 / 371 / 364<br>370 | 345 / 282 / 292<br>306 (-11.0 pp) ↓† | 372 / 333 / 370<br>358 (-2.0 pp) | 370 / 315 / 321<br>335 (-6.0 pp) |
| GG3 (786) | 506 / 489 / 522<br>506 | 488 / 469 / 448<br>468 (-4.7 pp) ↓ | 471 / 493 / 489<br>484 (-2.7 pp)† | 454 / 487 / 481<br>474 (-4.0 pp) ↓ |
| GG4 (653) | 376 / 404 / 425<br>402 | 377 / 331 / 344<br>351 (-7.8 pp) | 372 / 389 / 395<br>385 (-2.5 pp) | 351 / 342 / 362<br>352 (-7.7 pp) ↓ |
| GG5 (827) | 652 / 634 / 645<br>644 | 598 / 609 / 632<br>613 (-3.7 pp) ↓† | 641 / 628 / 649<br>639 (-0.5 pp) | 590 / 588 / 633<br>604 (-4.8 pp) ↓ |
| **QWK** | 0.849 / 0.849 / 0.856 | 0.845 / 0.839 / 0.844 | 0.844 / 0.856 / 0.851 | 0.843 / 0.842 / 0.845 |

**Karolinska**

| Grade (slides) | Original | Macenko | Augmentation | Both |
|---|---|---|---|---|
| Benign (1635) | 1563 / 1559 / 1556<br>1559 | 1551 / 1562 / 1566<br>1560 (+0.0 pp) | 1562 / 1574 / 1567<br>1568 (+0.5 pp) | 1567 / 1575 / 1554<br>1565 (+0.4 pp) |
| GG1 (1542) | 1323 / 1336 / 1311<br>1323 | 1356 / 1324 / 1360<br>1347 (+1.5 pp) | 1309 / 1321 / 1303<br>1311 (-0.8 pp) | 1299 / 1331 / 1329<br>1320 (-0.2 pp) |
| GG2 (567) | 263 / 250 / 281<br>265 | 270 / 256 / 245<br>257 (-1.4 pp) | 281 / 247 / 287<br>272 (+1.2 pp) | 305 / 264 / 274<br>281 (+2.9 pp)† |
| GG3 (269) | 78 / 78 / 85<br>80 | 71 / 75 / 74<br>73 (-2.6 pp) ↓ | 53 / 88 / 79<br>73 (-2.6 pp)† | 62 / 94 / 67<br>74 (-2.2 pp) |
| GG4 (409) | 279 / 282 / 278<br>280 | 267 / 280 / 282<br>276 (-0.8 pp) | 287 / 268 / 265<br>273 (-1.5 pp) | 284 / 273 / 296<br>284 (+1.1 pp) |
| GG5 (213) | 135 / 120 / 136<br>130 | 134 / 147 / 135<br>139 (+3.9 pp) | 138 / 133 / 144<br>138 (+3.8 pp) | 153 / 130 / 139<br>141 (+4.9 pp) |
| **QWK** | 0.898 / 0.899 / 0.898 | 0.897 / 0.898 / 0.898 | 0.904 / 0.896 / 0.897 | 0.899 / 0.898 / 0.899 |

**Both centres, QWK:** Original 0.885; Macenko 0.880; Augmentation 0.885; Both 0.881 (mean of the seeds).

## Where the Radboud GG2 slides go

Mean number of the 574 slides given each grade (three seeds).

| Condition | Benign | GG1 | GG2 | GG3 | GG4 | GG5 | below GG2 | above GG2 |
|---|---|---|---|---|---|---|---|---|
| Original | 11.3 | 99.0 | 369.7 | 76.7 | 9.0 | 8.3 | 110.3 | 94.0 |
| Macenko | 11.7 | 130.7 | 306.3 | 100.7 | 14.3 | 10.3 | 142.3 | 125.3 |
| Augmentation | 11.7 | 110.7 | 358.3 | 76.3 | 7.3 | 9.7 | 122.3 | 93.3 |
| Both | 10.0 | 113.0 | 335.3 | 93.7 | 12.3 | 9.7 | 123.0 | 115.7 |

Macenko loses GG2 slides in both directions: +32 below GG2 and +31 above it. The model
becomes less exact around GG2; it does not simply grade lower.

## Slides from the other centre (experiment C)

Models trained on one centre only. Drop = QWK of the other centre's model minus QWK of the own centre's
model, on the same slides; three seeds, then the mean. **Real gain** = all three drops smaller than all three
original drops and the means at least 0.05 apart (rules written before the repeats, 2026-12-22 and 2026-12-24).

**Tested on Radboud**

| Condition | QWK, own centre's model | QWK, other centre's model | drop | real gain | GG2 caught of 574: own → other |
|---|---|---|---|---|---|
| Original | 0.848 | 0.614 / 0.654 / 0.650<br>0.639 | -0.235 / -0.188 / -0.203<br>**-0.209** | – | 366 → 134 |
| Macenko | 0.835 | 0.736 / 0.738 / 0.735<br>0.737 | -0.099 / -0.100 / -0.097<br>**-0.099** | **yes** | 322 → 212 |
| Augmentation | 0.846 | 0.694 / 0.666 / 0.658<br>0.673 | -0.147 / -0.184 / -0.190<br>**-0.174** | no | 363 → 179 |
| Both | 0.840 | 0.748 / 0.748 / 0.735<br>0.744 | -0.088 / -0.094 / -0.108<br>**-0.097** | **yes** | 322 → 291 |

**Tested on Karolinska**

| Condition | QWK, own centre's model | QWK, other centre's model | drop | real gain | GG2 caught of 567: own → other |
|---|---|---|---|---|---|
| Original | 0.899 | 0.076 / 0.054 / 0.106<br>0.079 | -0.821 / -0.845 / -0.794<br>**-0.820** | – | 249 → 139 |
| Macenko | 0.904 | 0.629 / 0.592 / 0.666<br>0.629 | -0.275 / -0.311 / -0.238<br>**-0.275** | **yes** | 263 → 139 |
| Augmentation | 0.899 | 0.247 / 0.139 / 0.203<br>0.196 | -0.654 / -0.761 / -0.694<br>**-0.703** | **yes** | 261 → 224 |
| Both | 0.903 | 0.635 / 0.633 / 0.680<br>0.650 | -0.267 / -0.270 / -0.222<br>**-0.253** | **yes** | 280 → 150 |

## External slides (PAR, 339 slides)

QWK against each pathologist; three seeds, then the mean. The two pathologists agree with each other at 0.81.
**Really worse** = against both pathologists, all three runs below all three original runs and the mean at
least 0.05 lower (rule written before the grading, 2026-12-27). "Unclear" does not mean as good.

| Condition | pathologist 1 | pathologist 2 | benign (162) called ISUP 3+ | really worse than original |
|---|---|---|---|---|
| Original | 0.670 / 0.669 / 0.747<br>0.696 | 0.646 / 0.649 / 0.718<br>0.671 | 32 / 31 / 24 | – |
| Macenko | 0.564 / 0.598 / 0.617<br>0.593 | 0.576 / 0.624 / 0.634<br>0.611 | 40 / 34 / 31 | **yes** |
| Augmentation | 0.561 / 0.707 / 0.585<br>0.618 | 0.545 / 0.690 / 0.584<br>0.606 | 45 / 24 / 42 | unclear |
| Both | 0.581 / 0.660 / 0.558<br>0.600 | 0.591 / 0.672 / 0.576<br>0.613 | 39 / 27 / 41 | unclear |

## Figures

![fig1_qwk_vs_gg2](fig1_qwk_vs_gg2.png)

**Figure 1.** On Radboud, normalisation leaves QWK almost unchanged but catches fewer GG2 slides. Points: training seeds; line and number: mean.

![fig2_change_per_grade](fig2_change_per_grade.png)

**Figure 2.** Change in sensitivity from the mean of the original runs, per grade group and centre. Points: seeds; line: mean.

![fig3_where_gg2_goes](fig3_where_gg2_goes.png)

**Figure 3.** The grade given to the 574 Radboud GG2 slides. With normalisation the extra errors go both below and above GG2.

![fig4_other_centre](fig4_other_centre.png)

**Figure 4.** QWK on each centre's slides with a model from the same centre and from the other one. One line per training seed; number: mean QWK of the other centre's models.
