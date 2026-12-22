#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
add_g1_runs.py  --  在分组划分的工作目录 G1work 里追加灵敏度和消融两组训练。

放在 work 下（与 G1work 同级），并把 spatial_loss_ablation.py 放在同一目录:
    python add_g1_runs.py --dry-run    # 只检查并打印，不写任何文件
    python add_g1_runs.py              # 执行

它只改 G1work，做三件事（全部检查通过后才开始写入，每个被改的文件先备份为 .bak-<时间戳>）:
  1. 用 spatial_loss_ablation.py 替换 G1work/spatial_loss.py。
     新文件增加三个消融开关和可配置的 τ、λ；三个开关全开时，计算与原文件逐位一致。
  2. 给 G1work/train_one.py 打 5 处补丁：按清单行设置开关和 τ、λ，并把核对条件从
     "三个开关必须为 1"改为"损失函数的实际设置必须与清单一致"。
  3. 向 G1work/run_manifest.csv 和 eval_runs.csv 追加 21 行:
       S01-S12  τ=0.25 / τ=0.65 / λ=0.025 / λ=0.10，各种子 0-2（灵敏度）
       D01-D09  去孤立度 / 去颜色项 / 去标注保护，各种子 0-2（消融）

必须在队列空闲时运行：G1work/status.json 存在且 stage 不是 complete 时脚本拒绝执行
（主对比还没开始跑、status.json 不存在时可以运行，追加的训练会排在 G01-G10 之后）。
追加后用 python run_grouped.py G1work 启动，已完成的训练会自动跳过。
"""
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "G1work"
NEW_LOSS = HERE / "spatial_loss_ablation.py"
DRY = "--dry-run" in sys.argv
STAMP = time.strftime("%Y%m%d-%H%M%S")
OLD_LOSS_SHA = "ca4690e20899b42ca239304b02165e116f6a68030d142e686c57d44e0e28f61b"   # 原文件，去掉 \r 后
BASELINE_GROUP = "y26n_base_grp"
SEEDS = (0, 1, 2)

PATCHES = [
    ('from spatial_loss import NICSLTrainer, NICSLoss',
     'import spatial_loss\nfrom spatial_loss import NICSLTrainer, NICSLoss'),
    ('spatial=row["variant"]=="spatial"',
     'spatial=row["variant"].startswith("spatial")'),
    ('assert row["status"]=="pending" and row["variant"] in ("spatial","base")',
     'assert row["status"]=="pending" and (spatial or row["variant"]=="base")\n'
     '    flags={k:row[k]=="1" for k in ("use_iso","use_color","use_protect")} if spatial else {}\n'
     '    if spatial:\n'
     '        spatial_loss.CONFIG.update(lam=float(row["lam"]),tau=float(row["tau"]),**flags)'),
    ('assert all(row[k]=="1" for k in ("use_iso","use_color","use_protect"))',
     'stats.update({k:bool(getattr(loss,k)) for k in flags}); assert all(stats[k]==v for k,v in flags.items()),stats'),
    ('assert type(loss).__name__=="E2ELoss"',
     'assert not isinstance(loss,NICSLoss) and (type(loss).__name__=="E2ELoss" or "yolo26" not in Path(row["weights"]).name),stats'),
]

# (档, 序号前缀, 变体名, tau, lam, use_iso, use_color, use_protect, 优先级)
SPATIAL = [
    ("S", "spatial-tau025",    "0.25", "0.05",  "1", "1", "1", "2"),
    ("S", "spatial-tau065",    "0.65", "0.05",  "1", "1", "1", "2"),
    ("S", "spatial-lam0025",   "0.45", "0.025", "1", "1", "1", "2"),
    ("S", "spatial-lam010",    "0.45", "0.10",  "1", "1", "1", "2"),
    ("D", "spatial-noiso",     "0.45", "0.05",  "0", "1", "1", "3"),
    ("D", "spatial-nocolor",   "0.45", "0.05",  "1", "0", "1", "3"),
    ("D", "spatial-noprotect", "0.45", "0.05",  "1", "1", "0", "3"),
]


def sha_nocr(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r", b"")).hexdigest()


def read_csv(path, encoding):
    with open(path, newline="", encoding=encoding) as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def backup(path):
    shutil.copy2(path, path.with_name(path.name + ".bak-" + STAMP))


def main():
    man, evr = ROOT / "run_manifest.csv", ROOT / "eval_runs.csv"
    loss_py, train_py, status = ROOT / "spatial_loss.py", ROOT / "train_one.py", ROOT / "status.json"
    for p in (man, evr, loss_py, train_py, ROOT / "grouped_split.json", NEW_LOSS):
        if not p.is_file():
            raise SystemExit("找不到 %s" % p)
    if status.is_file():
        stage = json.loads(status.read_text(encoding="utf-8")).get("stage")
        if stage != "complete":
            raise SystemExit("G1work/status.json 的 stage 为 %r：队列未空闲，请等当前这批训练和评估结束后再运行" % stage)

    # ---- 1. 损失函数文件
    cur, new = sha_nocr(loss_py), sha_nocr(NEW_LOSS)
    if cur == new:
        loss_action = "已是新版本，跳过"
    elif cur == OLD_LOSS_SHA:
        loss_action = "替换为新版本"
    else:
        raise SystemExit("G1work/spatial_loss.py 与预期的原文件不一致（可能已被改动），未做任何修改")

    # ---- 2. train_one.py 补丁
    raw = train_py.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    already = "spatial_loss.CONFIG.update" in text
    if already:
        train_action = "已打过补丁，跳过"
    else:
        for old, new_text in PATCHES:
            if text.count(old) != 1:
                raise SystemExit("train_one.py 中应恰好出现一次的片段出现了 %d 次，未做任何修改:\n  %s" % (text.count(old), old))
        for old, new_text in PATCHES:
            text = text.replace(old, new_text)
        compile(text, str(train_py), "exec")            # 语法检查
        train_action = "打 %d 处补丁" % len(PATCHES)

    # ---- 3. 清单行
    mf, mrows = read_csv(man, "utf-8")
    ef, erows = read_csv(evr, "utf-8-sig")
    t_sp = next((r for r in mrows if r["variant"] == "spatial"), None)
    if t_sp is None:
        raise SystemExit("run_manifest.csv 中缺少可作模板的 spatial 行")
    if t_sp["tier"] != "G1" or t_sp["split"] != "grp":
        raise SystemExit("G1work/run_manifest.csv 不是分组划分的清单，未做任何修改")
    have_runs, have_eval = {r["run_id"] for r in mrows}, {r["name"] for r in erows}
    new_m, new_e = [], []
    counters = {}

    def add(tier, tmpl, model_tag, variant, seed, **over):
        counters[tier] = counters.get(tier, 0) + 1
        run_id = "%s%02d" % (tier, counters[tier])
        name = "%s_%s_%s_grp_s%d" % (run_id, model_tag, variant, seed)
        out_dir = str(Path(tmpl["project"]) / name)
        if run_id not in have_runs:
            row = dict(tmpl)
            row.update(run_id=run_id, tier="G1", name=name, variant=variant, seed=str(seed), output_dir=out_dir,
                       status="pending", **over)
            new_m.append(row)
        if name not in have_eval:
            new_e.append(dict(name=name, group="%s_%s_grp" % (model_tag, variant), seed=str(seed),
                              baseline_group=BASELINE_GROUP,
                              test_json=str(Path(out_dir) / "eval_test" / "predictions.jsonl"),
                              val_json=str(Path(out_dir) / "eval_val" / "predictions.jsonl")))

    for tier, variant, tau, lam, iso, color, prot, prio in SPATIAL:
        for seed in SEEDS:
            add(tier, t_sp, "y26n", variant, seed, priority=prio, tau=tau, lam=lam, use_iso=iso, use_color=color,
                use_protect=prot, est_minutes="36.43",
                notes="灵敏度/消融（分组划分）：与同种子基线及完整惩罚对照")
    print("G1work/spatial_loss.py : %s" % loss_action)
    print("G1work/train_one.py    : %s" % train_action)
    print("run_manifest.csv      : 追加 %d 行；eval_runs.csv: 追加 %d 行" % (len(new_m), len(new_e)))
    for r in new_m:
        print("   %-4s %-40s tau=%-4s lam=%-4s iso/color/protect=%s%s%s seed=%s" % (
            r["run_id"], r["name"], r["tau"] or "-", r["lam"] or "-", r["use_iso"] or "-", r["use_color"] or "-",
            r["use_protect"] or "-", r["seed"]))
    if DRY:
        print("dry-run：未写入任何文件。")
        return

    if loss_action.startswith("替换"):
        backup(loss_py)
        shutil.copyfile(NEW_LOSS, loss_py)
    if not already:
        backup(train_py)
        train_py.write_bytes(text.replace("\n", nl).encode("utf-8"))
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
    print("完成。启动: python -B -u run_grouped.py G1work   （已完成的训练会跳过）")


if __name__ == "__main__":
    main()
