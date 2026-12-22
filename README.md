# Evaluating Landslide Detectors on InSAR Images: Effects of Data Splits, Random Seeds, and Operating Points

This repository provides the split lists, experiment settings, scripts and evaluation tables for our study of landslide detection on InSAR images. The experiments compare three ways of splitting 4,984 tiles derived from 462 source images.

**[Download the original dataset from Cai et al. (2023)](https://github.com/whuinsar/Automatic_Landslides_identification_with_InSAR)**. The current release excludes images, annotations, trained weights and per-image predictions. Each row in the [split list](splits/insar_landslide_splits.csv) identifies a tile by its original filename stem.

## Experiment guide

| Split | Training tiles | Validation tiles | Test tiles | Training runs | Evaluation tables |
|---|---:|---:|---:|---:|---|
| Random by tile | 2,990 | 996 | 998 | 10 | [Awork](evaluation/Awork/) |
| Random by tile, with training crops | 2,990 | 996 | 998 | 3 | [Bwork](evaluation/Bwork/) |
| Random by tile, doubled schedule (200 epochs) | 2,990 | 996 | 998 | 3 | [Hwork](evaluation/Hwork/) |
| Random by tile, with training crops, doubled schedule (100 epochs) | 2,990 | 996 | 998 | 3 | [Iwork](evaluation/Iwork/) |
| Grouped by source image | 2,992 | 1,000 | 992 | 42 | [G1work](evaluation/G1work/) |
| Prefix held out | 2,988 | 988 | 1,008 | 10 | [G2work](evaluation/G2work/) |

Counts refer to the original tiles before adding training crops. Bwork, Hwork and Iwork reuse three Awork baseline evaluations for paired comparisons, and Iwork also repeats the three Bwork evaluations. The six rows represent **71 distinct training runs**. Hwork and Iwork double the number of training iterations of Awork and Bwork. They are published as run lists and evaluation tables, and `prepare_workspace.py` does not configure them. Their run lists were regenerated from the script that defined these runs (`scripts/history/add_budget_control.py`), and the weights and predictions of these six runs are no longer available.

For the prefix-held-out split, the test set contains all tiles with prefix `S157_1`. Compare the [ten runs](evaluation/G2work/metrics_per_run.csv) or the [five paired seeds](evaluation/G2work/paired_summary.csv). The [K07–K10 tables](evaluation/G2work/K07-K10/) isolate the added runs for seeds 3 and 4. These four runs are already included in the ten-run tables.

## Reproduce the comparisons

| Path | What to use it for |
|---|---|
| [splits/](splits/README_splits.md) | Map original filenames to tile IDs and subsets. Inspect the 86 flagged renderings. |
| [run_lists/](run_lists/) | Match training settings and evaluation groups by run name and seed. |
| [config/](config/) | Recover dataset configurations, file checksums and source-image groups for resampling. |
| [scripts/](scripts/) | Train the detectors, evaluate predictions and inspect the spatial penalty. |
| [evaluation/](evaluation/README.md) | Compare per-run metrics, operating points, paired differences and sensitivity analyses. |
| [Reproduction guide](REPRODUCE.md) | Configure a local workspace with a separately obtained dataset and initialization weights. |

To verify the published tables and split assignments with Python 3, run the following command from the repository root. This check requires no imagery, weights or GPU.

```bash
python verify_release.py
```

## Licenses

The licenses below cover only the rights held by the project contributors.

| Material | License |
|---|---|
| Python and PowerShell code in the repository root and `scripts/` | [GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`) |
| Original documentation, experiment settings, run lists, split assignments and evaluation tables in this release | [Creative Commons Attribution 4.0 International](licenses/CC-BY-4.0.txt) (`CC-BY-4.0`) |

When sharing the CC BY material, credit [the project contributors](https://github.com/ay0510-hub/insar-landslide-dataset), link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and indicate any changes. No attribution is required for facts outside the scope of copyright and related rights.

**Software and weights.** The training scripts extend [Ultralytics 8.4.184](https://github.com/ultralytics/ultralytics/tree/v8.4.184), distributed under the [upstream AGPL license](https://github.com/ultralytics/ultralytics/blob/v8.4.184/LICENSE). The contributors adapted the detection trainer to use a custom spatial penalty. They published these changes on 2026-12-22 in `scripts/*/spatial_loss.py` and `scripts/history/spatial_loss_ablation.py`. The software is provided without warranty. Obtain dependencies and pretrained weights separately under their respective terms.

**Source data.** The project contributors grant no rights to third-party imagery, annotations or other third-party material, including any copies in earlier revisions. The split tables use the original filenames to identify the tiles. Obtain the dataset from [Cai et al.](https://github.com/whuinsar/Automatic_Landslides_identification_with_InSAR) and consult the rights holders about permissions for reuse or redistribution.

## Dataset reference

J. Cai, L. Zhang, J. Dong, J. Guo, Y. Wang and M. Liao (2023). [Automatic identification of active landslides over wide areas from time-series InSAR measurements using Faster RCNN](https://doi.org/10.1016/j.jag.2023.103516). *International Journal of Applied Earth Observation and Geoinformation*, 124, 103516.
