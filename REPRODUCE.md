# Reproducing the experiments

## 1. Inspect the published results

Run `python verify_release.py` from the repository root. This standard-library check validates the split assignments, group membership, run lists, operating-point coverage, the four added runs and the five-seed G2 means. It also checks that the full-test AP values in the sensitivity analysis agree with the original tables.

## 2. Prepare local inputs

Obtain the dataset from [Cai et al.](https://github.com/whuinsar/Automatic_Landslides_identification_with_InSAR). The experiments used a single-class YOLO export of the 4,984 tiles listed in [the split table](splits/README_splits.md). If the download contains VOC XML, convert the boxes to normalized YOLO text locally. Each line should contain class 0 followed by center x, center y, width and height. Keep each matching JPG and TXT under separate `images/` and `labels/` directories. Nested split directories are accepted. Match by the original stem or by the six-digit local ID.

The checker verifies the stored annotation checksum and the number of boxes. A difference in decimal formatting or box order can change the checksum. If conversion differs, review the export before treating it as the one used in the study. The repository does not include a verified converter for the original VOC archive.

```bash
python prepare_workspace.py --data PATH_TO_YOLO_DATA --check-only
```

The training scripts use Ultralytics 8.4.184, PyTorch, torchvision, Pillow, NumPy, PyYAML and OpenCV. The reference setup used CUDA device 0, batch size 32, input size 416, zero data-loader workers and disabled automatic mixed precision. The optional queue wrappers use Windows APIs. Install the dependencies for your GPU separately and supply YOLO26n initialization weights. The SHA-256 digest of the initialization file used here is `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`.

## 3. Create a working copy

For just the ten prefix-held-out runs, use the following command from the repository root, replacing the two input paths.

```bash
python prepare_workspace.py --groups G2work --data PATH_TO_YOLO_DATA --weights PATH_TO_YOLO26N_PT
```

Omit `--groups G2work` to prepare all four work folders. For a configuration-only preview, omit both input paths and add `--output preview`. Each invocation writes to a new directory. The default is `work/`. Input files are copied and remain unchanged.

The preparation script expands `@WORK@` to each work folder's absolute path. Published manifests preserve the original queue settings. The value `pending` describes the training queue at launch. A01 and A06 originally reused existing runs. A new workspace schedules both for training so that no previous checkpoint is required.

## 4. Train and evaluate

For G2, run the following commands from the repository root. The first command trains and evaluates all ten models. The second recomputes the aligned exclusion analysis from the predictions.

```bash
python work/G2work/run_matrix.py
python work/excl_audit/eval_exclude_aligned.py G2work
```

For all four groups, first generate training crops for Bwork and G1work. Each uses 2,972 additional 320-pixel crops. Then run Awork before Bwork because the paired evaluation needs Awork predictions. The following commands assume all four folders are in the default workspace.

```bash
cd work/Bwork
python -c "from pathlib import Path; from insar_tiles import prepare_tiled_dataset; prepare_tiled_dataset(Path('config/data_full.yaml'))"
cd ../G1work
python -c "from pathlib import Path; from insar_tiles import prepare_tiled_dataset; prepare_tiled_dataset(Path('config/data.yaml'))"
cd ../..
python work/Awork/run_matrix.py
python work/Bwork/run_matrix.py
python work/G1work/run_matrix.py
python work/G2work/run_matrix.py
python work/G1work/eval_pooled.py
python work/excl_audit/eval_exclude_aligned.py G1work G2work
```

Each `run_matrix.py` writes new results under its own work folder. The checked-in [tables](evaluation/README.md) remain separate for comparison. `scripts/history/` and the older Awork and Bwork `prepare.py` scripts document how the experiment was extended. They expect historical inputs and are unnecessary when using the published final run lists.

Hwork and Iwork are not created by `prepare_workspace.py`. Their [run lists](run_lists/) give the settings that differ from Awork and Bwork: 200 epochs for whole tiles in Hwork and 100 epochs for tiles plus crops in Iwork, with the mosaic and warm-up settings listed there. The script that defined these runs appends them to the Awork and Bwork lists, so `@WORK@` in the Hwork and Iwork lists stands for those two folders.
