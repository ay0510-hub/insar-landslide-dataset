#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
add_g1_noiso_seeds.py  --  给"去孤立项"变体（spatial-noiso）补种子 3、4，共 2 次训练。

放在 work 下（与 G1work 同级）:
    python add_g1_noiso_seeds.py --dry-run    # 只检查并打印，不写任何文件
    python add_g1_noiso_seeds.py              # 执行

它只改 G1work 里的两个清单文件（写入前各备份为 .bak-<时间戳>），不动代码、数据和已有结果:
  run_manifest.csv  追加 2 行，逐列复制现有的 spatial-noiso 行（D01），只改
                    run_id、name、seed、output_dir、status
  eval_runs.csv     追加 2 行，组名与 D01-D03 相同（y26n_spatial-noiso_grp），
                    评估时自动并入该组，成为 5 个种子

前提（任何一条不满足就停止，不写入）:
  - G1work/status.json 不存在，或 stage 为 complete（队列空闲）
  - 清单里已有 spatial-noiso 的种子 0、1、2，且三行的 τ、λ 和三个开关一致
  - 清单里已有同为种子 3、4 的基线行和完整惩罚行（配对比较要用）
  - train_one.py 和 spatial_loss.py 已是 add_g1_runs.py 安装的消融版本

追加后启动:  python -B -u run_grouped.py G1work     （已完成的 40 次训练会跳过）
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "G1work"
DRY = "--dry-run" in sys.argv
STAMP = time.strftime("%Y%m%d-%H%M%S")
VARIANT = "spatial-noiso"
NEW_SEEDS = ("3", "4")
KEEP_EQUAL = ("tier", "priority", "weights", "variant", "data_yaml", "split", "epochs", "close_mosaic",
              "tau", "lam", "use_iso", "use_color", "use_protect", "extra_args", "project")


def read_csv(path, encoding):
    with open(path, newline="", encoding=encoding) as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def backup(path):
    shutil.copy2(path, path.with_name(path.name + ".bak-" + STAMP))


def stop(msg):
    raise SystemExit(msg + "\n未做任何修改。")


def main():
    man, evr = ROOT / "run_manifest.csv", ROOT / "eval_runs.csv"
    loss_py, train_py, status = ROOT / "spatial_loss.py", ROOT / "train_one.py", ROOT / "status.json"
    for p in (man, evr, loss_py, train_py):
        if not p.is_file():
            stop("找不到 %s" % p)
    if status.is_file():
        stage = json.loads(status.read_text(encoding="utf-8")).get("stage")
        if stage != "complete":
            stop("G1work/status.json 的 stage 为 %r：队列未空闲，请等当前这批训练和评估结束后再运行。" % stage)
    if "spatial_loss.CONFIG.update" not in train_py.read_text(encoding="utf-8"):
        stop("G1work/train_one.py 还不是消融版本（请先运行 add_g1_runs.py）。")
    loss_text = loss_py.read_text(encoding="utf-8")
    if "CONFIG" not in loss_text or "use_iso" not in loss_text:
        stop("G1work/spatial_loss.py 还不是消融版本（请先运行 add_g1_runs.py）。")

    mf, mrows = read_csv(man, "utf-8")
    ef, erows = read_csv(evr, "utf-8-sig")

    # ---- 模板：现有的 spatial-noiso 行
    tmpl_rows = [r for r in mrows if r["variant"] == VARIANT]
    old = sorted((r for r in tmpl_rows if r["seed"] in ("0", "1", "2")), key=lambda r: r["seed"])
    if [r["seed"] for r in old] != ["0", "1", "2"]:
        stop("run_manifest.csv 中 %s 的种子 0、1、2 不齐（找到 %s）。" % (VARIANT, [r["seed"] for r in tmpl_rows]))
    tmpl = old[0]
    for r in old[1:]:
        diff = [k for k in KEEP_EQUAL if r[k] != tmpl[k]]
        if diff:
            stop("%s 与 %s 在这些列上不一致: %s" % (r["run_id"], tmpl["run_id"], diff))
    if (tmpl["tier"], tmpl["split"]) != ("G1", "grp"):
        stop("G1work/run_manifest.csv 不是分组划分的清单。")
    if (tmpl["use_iso"], tmpl["use_color"], tmpl["use_protect"]) != ("0", "1", "1"):
        stop("%s 的开关不是 去孤立项=0、颜色项=1、标注保护=1: %s" % (
            tmpl["run_id"], (tmpl["use_iso"], tmpl["use_color"], tmpl["use_protect"])))
    t_eval = next((r for r in erows if r["name"] == tmpl["name"]), None)
    if t_eval is None:
        stop("eval_runs.csv 中找不到 %s。" % tmpl["name"])

    # ---- 配对对象：同种子的基线和完整惩罚
    def partner(variant, seed):
        return [r for r in mrows if r["variant"] == variant and r["seed"] == seed and r["epochs"] == tmpl["epochs"]
                and r["data_yaml"] == tmpl["data_yaml"]]
    for seed in NEW_SEEDS:
        for variant in ("base", "spatial"):
            got = partner(variant, seed)
            if len(got) != 1:
                stop("种子 %s 的 %s 行应恰有 1 行（同数据、同轮数），找到 %d 行。" % (seed, variant, len(got)))

    # ---- 新行
    prefix = tmpl["run_id"].rstrip("0123456789")
    used = [int(r["run_id"][len(prefix):]) for r in mrows
            if r["run_id"].startswith(prefix) and r["run_id"][len(prefix):].isdigit()]
    nxt = max(used) + 1
    model_tag = tmpl["name"].split("_")[1]                      # y26n
    have_names = {r["name"] for r in erows}
    new_m, new_e, skipped = [], [], []
    for seed in NEW_SEEDS:
        exist = [r for r in tmpl_rows if r["seed"] == seed]
        if exist:
            skipped.append("%s（种子 %s）" % (exist[0]["run_id"], seed))
            name, out_dir = exist[0]["name"], exist[0]["output_dir"]
        else:
            run_id = "%s%02d" % (prefix, nxt)
            nxt += 1
            name = "%s_%s_%s_grp_s%s" % (run_id, model_tag, VARIANT, seed)
            out_dir = str(Path(tmpl["project"]) / name)
            row = dict(tmpl)
            row.update(run_id=run_id, name=name, seed=seed, output_dir=out_dir, status="pending")
            if "notes" in row:
                row["notes"] = "消融补种子（去孤立项，种子 %s）：与同种子基线及完整惩罚对照" % seed
            new_m.append(row)
        if name not in have_names:
            e = dict(t_eval)
            e.update(name=name, seed=seed,
                     test_json=str(Path(out_dir) / "eval_test" / "predictions.jsonl"),
                     val_json=str(Path(out_dir) / "eval_val" / "predictions.jsonl"))
            new_e.append(e)

    print("模板行: %s  tau=%s lam=%s 开关(孤立/颜色/保护)=%s%s%s  epochs=%s" % (
        tmpl["run_id"], tmpl["tau"], tmpl["lam"], tmpl["use_iso"], tmpl["use_color"], tmpl["use_protect"], tmpl["epochs"]))
    if skipped:
        print("已存在，跳过: %s" % "、".join(skipped))
    print("run_manifest.csv: 追加 %d 行；eval_runs.csv: 追加 %d 行" % (len(new_m), len(new_e)))
    for r in new_m:
        print("   %-4s %-36s seed=%s  ->  %s" % (r["run_id"], r["name"], r["seed"], r["output_dir"]))
    for e in new_e:
        print("   评估: %-36s group=%s  baseline_group=%s" % (e["name"], e["group"], e["baseline_group"]))
    if DRY:
        print("dry-run：未写入任何文件。")
        return
    if not new_m and not new_e:
        print("没有需要追加的行。")
        return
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
    print("完成。启动: python -B -u run_grouped.py G1work   （已完成的训练会跳过，约 1.2 小时）")


if __name__ == "__main__":
    main()
