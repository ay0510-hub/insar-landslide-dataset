#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
add_g2_seeds.py  --  在 G2work（按文件名前缀留出 S157_1 的划分）上给基线和完整惩罚项各补种子 3、4，共 4 次训练。

放在 work 下（与 G2work 同级）:
    python add_g2_seeds.py --dry-run    # 只检查并打印，不写任何文件
    python add_g2_seeds.py              # 执行

它只改 G2work 里的两个清单文件（写入前各备份为 .bak-<时间戳>），不动代码、数据和已有结果:
  run_manifest.csv  追加 4 行，逐列复制现有的基线行（K01）和惩罚项行（K04），只改
                    run_id、name、seed、output_dir、status、notes
  eval_runs.csv     追加 4 行，组名与 K01-K06 相同（y26n_base_area、y26n_spatial_area），
                    评估时自动并入这两组，各成为 5 个种子
追加顺序为 种子 3 的基线、种子 3 的惩罚项、种子 4 的基线、种子 4 的惩罚项，
这样即使中途停下，已完成的种子也是成对的。

前提（任何一条不满足就停止，不写入）:
  - G2work/status.json 不存在，或 stage 为 complete（队列空闲）
  - 清单里已有基线和惩罚项各自的种子 0、1、2，且同一配置的三行在训练设置上完全一致
  - 惩罚项行为默认设置：tau=0.45、lam=0.05，三个开关（若有）均为 1
  - 当前环境的 ultralytics、torch 版本与已有训练一致（8.4.184、2.11.0）；
    若确认无妨，可加 --ignore-version 跳过这一条

追加后启动:  python -B -u run_grouped.py G2work     （已完成的 6 次训练会跳过）
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "G2work"
DRY = "--dry-run" in sys.argv
IGNORE_VERSION = "--ignore-version" in sys.argv
STAMP = time.strftime("%Y%m%d-%H%M%S")
OLD_SEEDS = ("0", "1", "2")
NEW_SEEDS = ("3", "4")
VARIANTS = ("base", "spatial")
EXPECT = {"ultralytics": "8.4.184", "torch": "2.11.0"}
KEEP_EQUAL = ("tier", "priority", "weights", "variant", "data_yaml", "split", "epochs", "close_mosaic",
              "tau", "lam", "use_iso", "use_color", "use_protect", "extra_args", "project")
CODE_FILES = ("train_one.py", "spatial_loss.py", "run_matrix.py")


def stop(msg):
    raise SystemExit(msg + "\n未做任何修改。")


def read_csv(path):
    """返回 (列名, 行, 写回时用的编码)。带 BOM 的文件写回时仍带 BOM。"""
    enc = "utf-8-sig" if path.read_bytes()[:3] == b"\xef\xbb\xbf" else "utf-8"
    with open(path, newline="", encoding=enc) as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader), enc


def write_csv(path, fields, rows, enc):
    shutil.copy2(path, path.with_name(path.name + ".bak-" + STAMP))
    with open(path, "w", newline="", encoding=enc) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def join(folder, *parts):
    """按清单里已有路径的写法拼路径（清单里是 Windows 路径，分隔符照原样）。"""
    sep = "\\" if "\\" in folder else "/"
    return sep.join([folder.rstrip("\\/")] + list(parts))


def installed_versions():
    try:
        from importlib import metadata
    except ImportError:
        return None
    out = {}
    for pkg in EXPECT:
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def main():
    man, evr, status = ROOT / "run_manifest.csv", ROOT / "eval_runs.csv", ROOT / "status.json"
    for p in (man, evr, ROOT / "grouped_split.json", ROOT / "run_matrix.py"):
        if not p.is_file():
            stop("找不到 %s" % p)
    if status.is_file():
        stage = json.loads(status.read_text(encoding="utf-8")).get("stage")
        if stage != "complete":
            stop("G2work/status.json 的 stage 为 %r：队列未空闲，请等当前这批训练和评估结束后再运行。" % stage)

    mf, mrows, menc = read_csv(man)
    ef, erows, eenc = read_csv(evr)
    for col in ("run_id", "name", "variant", "seed", "project", "output_dir", "status", "tier", "split", "epochs", "data_yaml"):
        if col not in mf:
            stop("run_manifest.csv 缺少列 %s。" % col)
    for col in ("name", "group", "seed", "baseline_group", "test_json", "val_json"):
        if col not in ef:
            stop("eval_runs.csv 缺少列 %s。" % col)
    keep = [k for k in KEEP_EQUAL if k in mf]

    # ---- 模板：两种配置各自的种子 0、1、2
    tmpl, t_eval, rows_of = {}, {}, {}
    for variant in VARIANTS:
        rows = [r for r in mrows if r["variant"] == variant]
        rows_of[variant] = rows
        old = sorted((r for r in rows if r["seed"] in OLD_SEEDS), key=lambda r: r["seed"])
        if [r["seed"] for r in old] != list(OLD_SEEDS):
            stop("run_manifest.csv 中 %s 的种子 0、1、2 不齐（找到 %s）。" % (variant, [r["seed"] for r in rows]))
        for r in old[1:]:
            diff = [k for k in keep if r[k] != old[0][k]]
            if diff:
                stop("%s 与 %s 在这些列上不一致: %s" % (r["run_id"], old[0]["run_id"], diff))
        tmpl[variant] = old[0]
        t_eval[variant] = next((r for r in erows if r["name"] == old[0]["name"]), None)
        if t_eval[variant] is None:
            stop("eval_runs.csv 中找不到 %s。" % old[0]["name"])
    b, s = tmpl["base"], tmpl["spatial"]
    if (b["tier"], b["split"]) != ("G2", "area") or (s["tier"], s["split"]) != ("G2", "area"):
        stop("G2work/run_manifest.csv 不是前缀留出划分（tier=G2、split=area）的清单。")
    for k in ("weights", "data_yaml", "epochs", "close_mosaic", "extra_args", "project"):
        if k in mf and b[k] != s[k]:
            stop("基线行 %s 与惩罚项行 %s 的 %s 不同，两者不是同一训练设置下的对照。" % (b["run_id"], s["run_id"], k))
    if (s.get("tau"), s.get("lam")) != ("0.45", "0.05"):
        stop("%s 不是默认设置的惩罚项（tau=%s，lam=%s）。" % (s["run_id"], s.get("tau"), s.get("lam")))
    switches = [s.get(k) for k in ("use_iso", "use_color", "use_protect") if k in mf]
    if any(v not in ("1", "") for v in switches):
        stop("%s 的三个开关不是全开: %s" % (s["run_id"], switches))
    if t_eval["spatial"]["baseline_group"] != t_eval["base"]["group"]:
        stop("eval_runs.csv 中惩罚项的 baseline_group（%s）不是基线的组名（%s）。" % (
            t_eval["spatial"]["baseline_group"], t_eval["base"]["group"]))

    # ---- 环境与代码是否和已有的 6 次训练一致
    notes = []
    ver = installed_versions()
    if ver is None or any(v is None for v in ver.values()):
        notes.append("当前 Python 读不到 ultralytics 或 torch 的版本（%s）。请确认启动队列用的是训练 K01-K06 的同一环境。" % ver)
    else:
        bad = ["%s %s（应为 %s）" % (p, ver[p], EXPECT[p]) for p in EXPECT if not ver[p].startswith(EXPECT[p])]
        if bad and not IGNORE_VERSION:
            stop("当前环境与已有训练的版本不一致: %s。\n补的种子要与 K01-K06 在同一环境下训练；确认无妨时可加 --ignore-version。" % "；".join(bad))
        notes.append("环境: ultralytics %s，torch %s%s" % (ver["ultralytics"], ver["torch"], "（版本不一致，已按 --ignore-version 继续）" if bad else ""))
    done = []
    pred_of = {e["name"]: e["test_json"] for e in erows}
    for variant in VARIANTS:
        for r in rows_of[variant]:
            if r["seed"] in OLD_SEEDS:
                f = Path(pred_of.get(r["name"]) or join(r["output_dir"], "eval_test", "predictions.jsonl"))
                if f.is_file():
                    done.append(f.stat().st_mtime)
                else:
                    notes.append("注意: 没有找到 %s 的测试集预测文件（%s），这次训练或评估似乎还没有完成，队列启动后会先补它。" % (r["run_id"], f))
    if done:
        for name in CODE_FILES:
            f = ROOT / name
            if f.is_file() and f.stat().st_mtime > min(done):
                notes.append("注意: G2work/%s 的修改时间（%s）晚于最早完成的一次评估（%s）。请确认改动不影响基线和默认惩罚项。" % (
                    name, time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)),
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(min(done)))))

    # ---- 新行：种子 3 的基线、惩罚项，种子 4 的基线、惩罚项
    prefix = b["run_id"].rstrip("0123456789")
    used = [int(r["run_id"][len(prefix):]) for r in mrows
            if r["run_id"].startswith(prefix) and r["run_id"][len(prefix):].isdigit()]
    nxt = max(used) + 1
    have_names = {r["name"] for r in erows}
    new_m, new_e, skipped = [], [], []
    for seed in NEW_SEEDS:
        for variant in VARIANTS:
            t = tmpl[variant]
            exist = [r for r in rows_of[variant] if r["seed"] == seed]
            if exist:
                skipped.append("%s（%s，种子 %s）" % (exist[0]["run_id"], variant, seed))
                name, out_dir = exist[0]["name"], exist[0]["output_dir"]
            else:
                run_id = "%s%02d" % (prefix, nxt)
                nxt += 1
                stem = t["name"][len(t["run_id"]):]                       # _y26n_base_area_s0
                if not stem.endswith("_s" + t["seed"]):
                    stop("%s 的名称不是以 _s%s 结尾，无法按同一规则命名新行。" % (t["name"], t["seed"]))
                name = run_id + stem[:-len(t["seed"])] + seed
                out_dir = join(t["project"], name)
                row = dict(t)
                row.update(run_id=run_id, name=name, seed=seed, output_dir=out_dir, status="pending")
                if "notes" in row:
                    row["notes"] = "前缀留出划分补种子（%s，种子 %s）：与同种子的另一配置成对比较" % ("基线" if variant == "base" else "惩罚项", seed)
                new_m.append(row)
            if name not in have_names:
                e = dict(t_eval[variant])
                e.update(name=name, seed=seed,
                         test_json=join(out_dir, "eval_test", "predictions.jsonl"),
                         val_json=join(out_dir, "eval_val", "predictions.jsonl"))
                new_e.append(e)

    print("模板行: 基线 %s，惩罚项 %s（tau=%s lam=%s）；epochs=%s，extra_args=%s" % (
        b["run_id"], s["run_id"], s.get("tau"), s.get("lam"), b["epochs"], b.get("extra_args", "")))
    for n in notes:
        print(n)
    if skipped:
        print("已存在，跳过: %s" % "、".join(skipped))
    print("run_manifest.csv: 追加 %d 行；eval_runs.csv: 追加 %d 行" % (len(new_m), len(new_e)))
    for r in new_m:
        print("   %-4s %-30s %-8s seed=%s  ->  %s" % (r["run_id"], r["name"], r["variant"], r["seed"], r["output_dir"]))
    for e in new_e:
        print("   评估: %-30s group=%-18s baseline_group=%s" % (e["name"], e["group"], e["baseline_group"] or "（无）"))
    try:
        minutes = sum(float(r["est_minutes"]) for r in new_m)
    except (KeyError, ValueError):
        minutes = None
    if DRY:
        print("dry-run：未写入任何文件。")
        return
    if not new_m and not new_e:
        print("没有需要追加的行。")
        return
    if new_m:
        write_csv(man, mf, mrows + new_m, menc)
    if new_e:
        write_csv(evr, ef, erows + new_e, eenc)
    print("完成。启动: python -B -u run_grouped.py G2work   （已完成的训练会跳过%s）" % (
        "，新增训练按清单估计约 %.1f 小时" % (minutes / 60.0) if minutes else ""))


if __name__ == "__main__":
    main()
