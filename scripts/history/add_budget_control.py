#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
add_budget_control.py  --  为"训练量对照"追加 6 次训练（不改动任何已有行和已有脚本）。

放在 work 下（与 Awork、Bwork 同级）运行一次:
    python add_budget_control.py            # 追加
    python add_budget_control.py --dry-run  # 只打印将要追加的行

追加内容
  Awork: H01-H03  整图训练 200 轮（种子 0-2），94 批/轮 = 18,800 次迭代
         close_mosaic=20，warmup_epochs=6.0（与 100 轮基线按训练进度对齐：末 10%、前 3%）
  Bwork: I01-I03  整图+切片训练 100 轮（种子 0-2），187 批/轮 = 18,700 次迭代
         close_mosaic=10，warmup_epochs=3.0
  两处 eval_runs.csv 各追加 3 行，基线组均为 y26n_base_rand（同种子的 A01-A03）。

说明
  * H 行的 tier 仍写 A、I 行的 tier 仍写 B：train_one.py 用 tier 判断训练集规模，这样无需改代码。
  * 框架按 ceil(训练图数/64)×轮数 选择优化器：两组均为 9,400，不超过 10,000，仍为 AdamW，
    与 train_one.py 中的断言一致。
  * 每个被修改的 CSV 先备份为 <文件名>.bak-<时间戳>；重复运行不会重复追加。
追加后按 README 的命令重新启动队列即可，已完成的训练会被跳过。
"""
import csv
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRY = "--dry-run" in sys.argv
STAMP = time.strftime("%Y%m%d-%H%M%S")

PLAN = {
    "Awork": dict(prefix="H", tier="A", tag="y26n_base_rand_e200", epochs=200, close_mosaic=20, warmup="6.0",
                  est="58.9", note="训练量对照：整图 200 轮 = 18800 次迭代，对齐切片 100 轮的 18700 次"),
    "Bwork": dict(prefix="I", tier="B", tag="y26n_base_slice_e100", epochs=100, close_mosaic=10, warmup="3.0",
                  est="55.1", note="训练量对照：整图+切片 100 轮 = 18700 次迭代，三个种子重跑原稿设置"),
}
SEEDS = (0, 1, 2)
BASELINE_GROUP = "y26n_base_rand"


def read_csv(path, encoding):
    with open(path, newline="", encoding=encoding) as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows, encoding):
    shutil.copy2(path, path.with_name(path.name + ".bak-" + STAMP))
    with open(path, "w", newline="", encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    for folder, p in PLAN.items():
        root = HERE / folder
        man, evr = root / "run_manifest.csv", root / "eval_runs.csv"
        if not man.is_file() or not evr.is_file():
            raise SystemExit("找不到 %s 或 %s：请把本脚本放在 Awork、Bwork 的上一级目录" % (man, evr))
        mf, mrows = read_csv(man, "utf-8")
        ef, erows = read_csv(evr, "utf-8-sig")
        tmpl = next((r for r in mrows if r["variant"] == "base" and r["status"] == "pending"), None)
        if tmpl is None:
            raise SystemExit("%s 中没有可作模板的 base/pending 行" % man)
        have_runs = {r["run_id"] for r in mrows}
        have_eval = {r["name"] for r in erows}
        new_m, new_e = [], []
        for k, seed in enumerate(SEEDS, 1):
            run_id = "%s%02d" % (p["prefix"], k)
            name = "%s_%s_s%d" % (run_id, p["tag"], seed)
            out_dir = str(Path(tmpl["project"]) / name)
            if run_id not in have_runs:
                row = dict(tmpl)
                row.update(run_id=run_id, tier=p["tier"], priority="8", name=name, epochs=str(p["epochs"]),
                           close_mosaic=str(p["close_mosaic"]), seed=str(seed),
                           extra_args="warmup_epochs=" + p["warmup"], output_dir=out_dir,
                           est_minutes=p["est"], status="pending", notes=p["note"])
                new_m.append(row)
            if name not in have_eval:
                new_e.append(dict(name=name, group=p["tag"], seed=str(seed), baseline_group=BASELINE_GROUP,
                                  test_json=str(Path(out_dir) / "eval_test" / "predictions.jsonl"),
                                  val_json=str(Path(out_dir) / "eval_val" / "predictions.jsonl")))
        print("== %s: 追加训练 %d 行，评估 %d 行" % (folder, len(new_m), len(new_e)))
        for r in new_m:
            print("   ", r["run_id"], r["name"], "epochs=" + r["epochs"], "close_mosaic=" + r["close_mosaic"],
                  r["extra_args"], "seed=" + r["seed"], "->", r["output_dir"])
        if DRY:
            continue
        if new_m:
            write_csv(man, mf, mrows + new_m, "utf-8")
        if new_e:
            write_csv(evr, ef, erows + new_e, "utf-8-sig")
    print("完成。" if not DRY else "dry-run：未写入任何文件。")


if __name__ == "__main__":
    main()
