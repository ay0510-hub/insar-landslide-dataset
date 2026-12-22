#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
add_g1_slices.py  --  在分组划分的工作目录 G1work 里准备"切片 × 训练量"的 2×2 对照。

放在 work 下（与 G1work 同级）:
    python add_g1_slices.py --dry-run    # 只检查并打印，不写任何文件
    python add_g1_slices.py              # 执行

它只改 G1work，做四件事（被改的文件先备份为 .bak-<时间戳>）:
  1. 调用 G1work/insar_tiles.py 里原有的 prepare_tiled_dataset，只对 G1 训练集的瓦片切片
     （320 x 320，名义重叠 25%，每张训练瓦片至多一个含完整目标的切片），
     写到 G1work/datasets/InSAR-tiled-320，并核对每个切片都来自训练集的瓦片。
  2. 写 G1work/config/data_slice.yaml（训练 = 整图 + 切片，验证和测试仍是整图）。
  3. 把 G1work/train_one.py 里的训练集数量检查改成按数据配置区分（整图 / 整图 + 切片）。
  4. 向 run_manifest.csv 和 eval_runs.csv 追加 9 行:
       L01-L03  整图，200 轮            （训练量 2 倍）
       P01-P03  整图 + 切片，50 轮      （训练量 1 倍）
       Q01-Q03  整图 + 切片，100 轮     （训练量 2 倍）
     训练量 1 倍的整图基线就是已有的 G01-G03。

必须在队列空闲时运行：G1work/status.json 存在且 stage 不是 complete 时脚本拒绝执行。
追加后用 python -B -u run_grouped.py G1work 启动，已完成的训练会自动跳过。
"""
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "G1work"
DRY = "--dry-run" in sys.argv
STAMP = time.strftime("%Y%m%d-%H%M%S")
BATCH = 32
SEEDS = (0, 1, 2)
BASELINE_GROUP = "y26n_base_grp"
# 序号前缀, 组名后缀, 数据配置, 轮数, close_mosaic, warmup_epochs, 预计分钟, 说明
PLAN = [
    ("L", "base_grp_e200",        "data.yaml",       200, 20, "6.0", "57.9", "整图 200 轮：训练量 2 倍的整图对照"),
    ("P", "base_slice_grp_e50",   "data_slice.yaml",  50,  5, "1.5", "27.7", "整图 + 切片 50 轮：训练量与 G01-G03 相同"),
    ("Q", "base_slice_grp_e100",  "data_slice.yaml", 100, 10, "3.0", "55.4", "整图 + 切片 100 轮：训练量与 L01-L03 相同"),
]
SLICE_CODE = ("from pathlib import Path\n"
              "from insar_tiles import prepare_tiled_dataset\n"
              "print(prepare_tiled_dataset(Path('config/data.yaml')))\n")


def stop(msg):
    raise SystemExit("停止: " + msg)


def read_csv(path, encoding):
    with open(path, newline="", encoding=encoding) as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def backup(path):
    shutil.copy2(path, path.with_name(path.name + ".bak-" + STAMP))


def n_rows(path):
    return sum(1 for line in path.read_text(encoding="utf-8-sig").splitlines() if line.split())


def check_slices(mix, train_dir, n_train):
    """Read train.txt and verify that it is the training tiles plus crops cut from those tiles only."""
    lines = [Path(x) for x in (mix / "train.txt").read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    tiles = {p.name for p in train_dir.glob("*.jpg")}
    full = [p for p in lines if p.parent.resolve() == train_dir.resolve()]
    crops = [p for p in lines if p.parent.resolve() == (mix / "images" / "train").resolve()]
    if len(full) + len(crops) != len(lines) or len(set(lines)) != len(lines):
        stop("train.txt 中有无法归类或重复的路径")
    if {p.name for p in full} != tiles or len(full) != n_train:
        stop("train.txt 中的整图与 G1 训练集不一致（%d 对 %d）" % (len(full), n_train))
    for p in crops:
        label = mix / "labels" / "train" / (p.stem + ".txt")
        if p.suffix != ".png" or p.stem not in tiles or not p.is_file() or not label.is_file() or n_rows(label) < 1:
            stop("切片 %s 不是来自训练集瓦片，或缺少图像、标注" % p.name)
    on_disk = {p.name for p in (mix / "images" / "train").glob("*.png")}
    if on_disk != {p.name for p in crops}:
        stop("InSAR-tiled-320/images/train 里的切片与 train.txt 不一致（可能混有旧文件）")
    return len(crops)


def main():
    man, evr = ROOT / "run_manifest.csv", ROOT / "eval_runs.csv"
    train_py, status, marker = ROOT / "train_one.py", ROOT / "status.json", ROOT / "grouped_split.json"
    data_yaml, slicer = ROOT / "config" / "data.yaml", ROOT / "insar_tiles.py"
    for p in (man, evr, train_py, marker, data_yaml, slicer):
        if not p.is_file():
            stop("找不到 %s" % p)
    info = json.loads(marker.read_text(encoding="utf-8"))
    if info.get("split") != "g1":
        stop("G1work 不是按原图分组划分（g1）的工作目录")
    if status.is_file():
        stage = json.loads(status.read_text(encoding="utf-8")).get("stage")
        if stage != "complete":
            stop("G1work/status.json 的 stage 为 %r：队列未空闲，请等当前这批训练和评估结束后再运行" % stage)
    n_train, n_val, n_batch = info["counts"]["train"]["images"], info["counts"]["val"]["images"], info["batches_per_epoch"]
    data = ROOT / "datasets" / "InSAR"
    mix = ROOT / "datasets" / "InSAR-tiled-320"
    train_dir = data / "images" / "train"

    # ---- train_one.py 的数量检查
    raw = train_py.read_bytes().decode("utf-8")
    old = "==(%d,%d,%d),stats" % (n_train, n_val, n_batch)
    patched = '"data_slice.yaml":' in raw
    if not patched and raw.count(old) != 1:
        stop("train_one.py 中没有找到唯一的数量检查语句 %s，脚本可能已被改动，请把该文件发给我" % old)

    mf, mrows = read_csv(man, "utf-8")
    ef, erows = read_csv(evr, "utf-8-sig")
    tmpl = next((r for r in mrows if r["variant"] == "base" and r["tier"] == "G1"), None)
    if tmpl is None:
        stop("run_manifest.csv 中缺少可作模板的 G1 基线行")

    if DRY:
        print("将对 G1 训练集的 %d 张瓦片切片（已存在则只核对），写 config/data_slice.yaml，" % n_train)
        print("修改 train_one.py 的数量检查（%s），并追加 9 行训练。dry-run：未写入任何文件。" % ("已改过" if patched else "待改"))
        return

    # ---- 1. 切片
    if not (mix / "train.txt").is_file():
        if mix.exists() and any(mix.rglob("*.png")):
            stop("%s 已存在但没有 train.txt，请先把这个文件夹改名或移走" % mix)
        env = dict(os.environ, YOLO_CONFIG_DIR=str(ROOT / "config"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                   MPLCONFIGDIR=str(ROOT / "config" / "mpl"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        print("正在切片（约需几分钟）……", flush=True)
        code = subprocess.call([sys.executable, "-B", "-c", SLICE_CODE], cwd=ROOT, env=env)
        if code or not (mix / "train.txt").is_file():
            stop("切片没有成功（退出码 %s），未改动 train_one.py 和运行清单" % code)
    n_crop = check_slices(mix, train_dir, n_train)
    n_mix = n_train + n_crop
    b_mix = math.ceil(n_mix / BATCH)
    print("切片核对通过: 整图 %d 张 + 切片 %d 张 = %d 张，每轮 %d 个批次" % (n_train, n_crop, n_mix, b_mix))
    it = {"G01-G03 整图 100 轮": 100 * n_batch, "P 整图+切片 50 轮": 50 * b_mix,
          "L 整图 200 轮": 200 * n_batch, "Q 整图+切片 100 轮": 100 * b_mix}
    for k, v in it.items():
        print("   %-22s %6d 次迭代" % (k, v))
    gap = abs(50 * b_mix - 100 * n_batch) / (100 * n_batch)
    if gap > 0.02:
        print("   注意: 两种数据的迭代数相差 %.1f%%，超过 2%%，请把这段输出发给我再决定是否启动" % (100 * gap))

    # ---- 2. 数据配置
    slice_yaml = ROOT / "config" / "data_slice.yaml"
    slice_yaml.write_text(
        "path: %s\ntrain: %s\nval: images/val\ntest: images/test\nnc: 1\nnames:\n- deformation_anomaly\n"
        % (data.as_posix(), (mix / "train.txt").as_posix()), encoding="utf-8")

    # ---- 3. train_one.py
    if not patched:
        new = '=={"data.yaml":(%d,%d,%d),"data_slice.yaml":(%d,%d,%d)}[Path(row["data_yaml"]).name],stats' % (
            n_train, n_val, n_batch, n_mix, n_val, b_mix)
        fixed = raw.replace(old, new)
        compile(fixed.replace("\r\n", "\n"), str(train_py), "exec")
        backup(train_py)
        train_py.write_bytes(fixed.encode("utf-8"))
        print("train_one.py: 数量检查已改为按数据配置区分")
    else:
        want = '"data_slice.yaml":(%d,%d,%d)' % (n_mix, n_val, b_mix)
        if want not in raw:
            stop("train_one.py 里已有的切片数量检查与当前切片数（%d）不符" % n_mix)
        print("train_one.py: 已改过，跳过")

    # ---- 4. 清单
    have_runs, have_eval = {r["run_id"] for r in mrows}, {r["name"] for r in erows}
    new_m, new_e = [], []
    for prefix, tag, yaml_name, epochs, close, warm, minutes, note in PLAN:
        for i, seed in enumerate(SEEDS, 1):
            run_id = "%s%02d" % (prefix, i)
            name = "%s_y26n_%s_s%d" % (run_id, tag, seed)
            out_dir = ROOT / "runs" / name
            if run_id not in have_runs:
                row = dict(tmpl)
                row.update(run_id=run_id, tier="G1", priority="4", name=name, variant="base",
                           data_yaml=str(ROOT / "config" / yaml_name), epochs=str(epochs), close_mosaic=str(close),
                           seed=str(seed), extra_args="warmup_epochs=" + warm, project=str(ROOT / "runs"),
                           output_dir=str(out_dir), est_minutes=minutes, status="pending", notes=note)
                new_m.append(row)
            if name not in have_eval:
                new_e.append(dict(name=name, group="y26n_" + tag, seed=str(seed), baseline_group=BASELINE_GROUP,
                                  test_json=str(out_dir / "eval_test" / "predictions.jsonl"),
                                  val_json=str(out_dir / "eval_val" / "predictions.jsonl")))
    if new_m:
        backup(man)
        with open(man, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=mf)
            w.writeheader()
            w.writerows(mrows + new_m)
    if new_e:
        backup(evr)
        with open(evr, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=ef)
            w.writeheader()
            w.writerows(erows + new_e)
    print("run_manifest.csv: 追加 %d 行；eval_runs.csv: 追加 %d 行" % (len(new_m), len(new_e)))
    for r in new_m:
        print("   %-4s %-36s %3s 轮  %s" % (r["run_id"], r["name"], r["epochs"], Path(r["data_yaml"]).name))
    print("完成。先试跑: cd G1work && python train_one.py P01 --pilot ；再启动: python -B -u run_grouped.py G1work")


if __name__ == "__main__":
    main()
