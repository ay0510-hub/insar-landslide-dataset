# Reading the evaluation tables

The run name joins the evaluation tables to [eval_runs.csv and run_manifest.csv](../run_lists/). Group comparisons pair runs by seed. Differences subtract the reference result from the comparison result.

| File | Unit of analysis |
|---|---|
| `metrics_per_run.csv` | One row per evaluated model, including AP50, AP75, mAP over IoU 0.50–0.95 and detection counts |
| `operating_points.csv` | Six confidence settings per run, with precision, recall and error counts |
| `summary_by_group.csv` | Group means and sample standard deviations across seeds |
| `paired_diff.csv` | Within-seed differences and bootstrap intervals |
| `paired_summary.csv` | Mean and sample standard deviation of paired differences |
| [G1work/pooled_per_run.csv](G1work/pooled_per_run.csv) | False positives reconsidered using annotations from other versions of the same source image |

The fixed thresholds are 0.25 and 0.45. The validation-selected settings target recall of 0.90, 0.92 or 0.94 on validation data, then apply that threshold to the test set. The matched test recall of 0.90 is a descriptive comparison that uses test labels.

## Prefix-held-out runs

| Seed | Baseline | Spatial penalty |
|---:|---|---|
| 0 | K01 | K04 |
| 1 | K02 | K05 |
| 2 | K03 | K06 |
| 3 | K07 | K08 |
| 4 | K09 | K10 |

The [added runs](G2work/K07-K10/metrics_per_run.csv) have 24 [operating-point rows](G2work/K07-K10/operating_points.csv) and 46 [paired metric differences](G2work/K07-K10/paired_diff.csv). Use the full [group summary](G2work/summary_by_group.csv) and [paired summary](G2work/paired_summary.csv) for five-seed estimates.

## Training-budget controls

[Hwork](Hwork/) trains the whole-tile baseline of the random split for 200 epochs, and [Iwork](Iwork/) trains tiles plus training crops for 100 epochs, both with seeds 0–2. Each doubles the training iterations of its counterpart in Awork or Bwork. The Hwork tables repeat the Awork baselines of the same seeds (A01–A03), and the Iwork tables repeat A01–A03 and B01–B03, so that the paired differences from the Awork baseline can be read from one folder.

## Rendering sensitivity

The [G1](G1work/evaluation_excl_aligned/) and [G2](G2work/evaluation_excl_aligned/) results use the same Ultralytics AP calculation as the primary evaluations. The `all` rows reproduce the primary AP results. The `excl` rows exclude flagged tiles from validation and testing without retraining.

| Split | Validation before / after | Test before / after |
|---|---:|---:|
| Grouped | 1,000 / 983 | 992 / 975 |
| Prefix held out | 988 / 988 | 1,008 / 922 |

`excl_only.csv` counts detections on the flagged test tiles alone. The two files beginning with `excl_` under [K07–K10](G2work/K07-K10/) are extracts from the aligned analysis. The older, alternative AP implementation is retained under [scripts/history/](../scripts/history/) for provenance.
