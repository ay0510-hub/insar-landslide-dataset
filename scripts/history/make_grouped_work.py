"""Build leakage-free work folders G1work / G2work from Awork and split_grouped.csv.

Put this file and split_grouped.csv in the folder that contains Awork (e.g. work), then

    python make_grouped_work.py            # checks only, writes nothing
    python make_grouped_work.py --apply    # builds G1work and G2work

Awork is only read, never changed, so this is safe while another queue is training there.

What it does for each split (g1 -> G1work, g2 -> G2work):
  1. checks every label file in Awork against the audited copy (sha1 column of the CSV);
  2. copies images and labels into datasets/InSAR/{images,labels}/{train,val,test} by the new split;
  3. copies the training / export / evaluation scripts, yolo26n.pt, config and ultralytics from Awork;
  4. replaces the three hard-coded dataset-size checks with the new counts, and makes the
     within-test bootstrap resample base images instead of single tiles;
  5. writes run_manifest.csv and eval_runs.csv (all runs pending, nothing reused).
"""
import csv, hashlib, json, math, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "Awork"
CSV = HERE / "split_grouped.csv"
SUBSETS = ("train", "val", "test")
PLAN = {
    "g1": dict(folder="G1work", tier="G1", split="grp", prefix="G", seeds=(0, 1, 2, 3, 4)),
    "g2": dict(folder="G2work", tier="G2", split="area", prefix="K", seeds=(0, 1, 2)),
}
BATCH = 32
COPY_SKIP = {"prepare.py", "run_all.py", "add_budget_control.py", "add_ablation_runs.py",
             "make_grouped_work.py", "run_grouped.py"}
NEED = ("train_one.py", "run_matrix.py", "eval_unified.py", "insar_tiled_predict.py",
        "spatial_loss.py", "yolo26n.pt", "run_manifest.csv")
OLD_BOOT = "W = rng.multinomial(test.n, np.full(test.n, 1.0 / test.n), size=a.boot).astype(float)"
NEW_BOOT = ('_grp = dict(csv.reader((ROOT/"config/test_groups.csv").open(encoding="utf-8")))\n'
            '    _ids = sorted({_grp[s] for s in test.stems})\n'
            '    _gi = np.array([_ids.index(_grp[s]) for s in test.stems])\n'
            '    W = rng.multinomial(len(_ids), np.full(len(_ids), 1.0 / len(_ids)), size=a.boot)[:, _gi].astype(float)')


def stop(msg):
    print("\n停止: " + msg)
    sys.exit(1)


def label_hash(path):
    return hashlib.sha1(path.read_bytes().replace(b"\r", b"").strip()).hexdigest()[:12]


def n_lines(path):
    return sum(1 for line in path.read_text(encoding="utf-8-sig").splitlines() if line.split())


def load_split():
    if not CSV.is_file():
        stop("找不到 %s" % CSV)
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 4984 or len({r["num"] for r in rows}) != 4984:
        stop("split_grouped.csv 应有 4984 行且编号不重复，实际 %d 行" % len(rows))
    for r in rows:
        r["stem"] = "%06d" % int(r["num"])
        if r["g1"] not in SUBSETS or r["g2"] not in SUBSETS or "label_sha1" not in r:
            stop("split_grouped.csv 版本不对：需要含 label_sha1 列的第二版")
    return rows


def check_source(rows):
    """Locate every image / label in Awork and compare the label with the audited copy."""
    for name in NEED:
        if not (SRC / name).exists():
            stop("Awork 中缺少 %s" % name)
    data = SRC / "datasets" / "InSAR"
    moved = bad = 0
    for r in rows:
        found = None
        for sub in (r["old_split"],) + tuple(s for s in SUBSETS if s != r["old_split"]):
            img = data / "images" / sub / (r["stem"] + ".jpg")
            if img.is_file():
                found = sub
                break
        if found is None:
            stop("Awork 数据集中找不到图像 %s.jpg" % r["stem"])
        moved += found != r["old_split"]
        lab = data / "labels" / found / (r["stem"] + ".txt")
        if not lab.is_file() or label_hash(lab) != r["label_sha1"] or n_lines(lab) != int(r["n_box"]):
            bad += 1
        r["src_img"], r["src_lab"] = img, lab
    if bad:
        stop("%d 个标注文件与审计时的版本不一致，编号对应关系可能已变，请先告知" % bad)
    if moved:
        stop("%d 张图不在 old_split 列记录的子集里，Awork 的划分与审计时不同" % moved)
    print("源数据核对通过: 4984 张图像和标注与审计版本一致")


def counts(rows, key):
    out = {}
    bases = defaultdict(set)
    for r in rows:
        bases[r["base"]].add(r[key])
    if any(len(v) != 1 for v in bases.values()):
        stop("%s: 同一原图被分到了多个子集" % key)
    for sub in SUBSETS:
        sel = [r for r in rows if r[key] == sub]
        out[sub] = dict(images=len(sel), boxes=sum(int(r["n_box"]) for r in sel),
                        bases=len({r["base"] for r in sel}))
    return out


def patch(path, old, new):
    raw = path.open(encoding="utf-8", newline="").read()       # newline="" keeps the file's own line endings
    if raw.count(old) != 1:
        stop("%s 中没有找到唯一的待替换语句:\n    %s\n脚本可能已被改动，请把该文件发给我" % (path.name, old))
    fixed = raw.replace(old, new)
    compile(fixed, str(path), "exec")                          # must still be valid Python
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(fixed)


def manifest_rows(dest, plan, fields):
    rows, evals = [], []
    i = 0
    for variant in ("base", "spatial"):
        for seed in plan["seeds"]:
            i += 1
            rid = "%s%02d" % (plan["prefix"], i)
            name = "%s_y26n_%s_%s_s%d" % (rid, variant, plan["split"], seed)
            out = dest / "runs" / name
            sp = variant == "spatial"
            row = dict.fromkeys(fields, "")
            row.update(run_id=rid, tier=plan["tier"], priority="1", name=name, weights=str(dest / "yolo26n.pt"),
                       variant=variant, data_yaml=str(dest / "config" / "data.yaml"), split=plan["split"],
                       epochs="100", close_mosaic="10", seed=str(seed), extra_args="warmup_epochs=3.0",
                       project=str(dest / "runs"), output_dir=str(out),
                       est_minutes="36.43" if sp else "28.96", status="pending",
                       notes="按原图分组的划分（%s），不复用旧权重" % plan["split"])
            if sp:
                row.update(tau="0.45", lam="0.05", use_iso="1", use_color="1", use_protect="1")
            rows.append(row)
            evals.append(dict(name=name, group="y26n_%s_%s" % (variant, plan["split"]), seed=str(seed),
                              baseline_group="y26n_base_%s" % plan["split"] if sp else "",
                              test_json=str(out / "eval_test" / "predictions.jsonl"),
                              val_json=str(out / "eval_val" / "predictions.jsonl")))
    return rows, evals


def build(key, rows, digest, apply):
    plan = PLAN[key]
    dest = HERE / plan["folder"]
    c = counts(rows, key)
    batches = math.ceil(c["train"]["images"] / BATCH)
    print("\n[%s] %s" % (key, dest))
    for sub in SUBSETS:
        print("  %-5s %4d 张图  %4d 个框  %3d 张原图" % (sub, c[sub]["images"], c[sub]["boxes"], c[sub]["bases"]))
    print("  每轮 %d 个批次；训练 %d 次（基线和空间惩罚各 %d 个种子）" % (batches, 2 * len(plan["seeds"]), len(plan["seeds"])))
    marker = dest / "grouped_split.json"
    if dest.exists():
        if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("csv_sha256") == digest:
            print("  已存在且与当前划分一致，跳过")
            return
        stop("%s 已存在但不是由当前 split_grouped.csv 生成的，请先改名或移走" % dest)
    if not apply:
        print("  （仅检查，未写入；加 --apply 才会创建）")
        return

    data = dest / "datasets" / "InSAR"
    for sub in SUBSETS:
        (data / "images" / sub).mkdir(parents=True)
        (data / "labels" / sub).mkdir(parents=True)
    for r in rows:
        shutil.copy2(r["src_img"], data / "images" / r[key] / r["src_img"].name)
        shutil.copy2(r["src_lab"], data / "labels" / r[key] / r["src_lab"].name)
    for sub in SUBSETS:                                   # verify what was written, from the files themselves
        imgs = {p.stem for p in (data / "images" / sub).glob("*.jpg")}
        labs = {p.stem: n_lines(p) for p in (data / "labels" / sub).glob("*.txt")}
        assert imgs == set(labs) and len(imgs) == c[sub]["images"], sub
        assert sum(labs.values()) == c[sub]["boxes"], sub

    for p in SRC.glob("*.py"):
        if p.name not in COPY_SKIP:
            shutil.copy2(p, dest / p.name)
    shutil.copy2(SRC / "yolo26n.pt", dest / "yolo26n.pt")
    if (SRC / "progress.ps1").is_file():
        shutil.copy2(SRC / "progress.ps1", dest / "progress.ps1")
    libs = [d for d in SRC.iterdir() if d.is_dir() and (d / "__init__.py").is_file()]   # vendored library code
    for d in libs:
        shutil.copytree(d, dest / d.name, ignore=shutil.ignore_patterns("__pycache__"))
    print("  库代码: %s" % (", ".join(d.name for d in libs) or "Awork 下没有，将使用环境中安装的 ultralytics"))
    cfg = dest / "config"
    cfg.mkdir()
    if (SRC / "config").is_dir():                          # Ultralytics settings and font, but not the old data files
        for p in (SRC / "config").iterdir():
            if p.is_dir() and p.name != "mpl":
                shutil.copytree(p, cfg / p.name)
            elif p.is_file() and p.name not in ("data.yaml", "data_snapshot.csv"):
                shutil.copy2(p, cfg / p.name)
    (cfg / "mpl").mkdir(exist_ok=True)
    (cfg / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n- deformation_anomaly\n"
        % data.as_posix(), encoding="utf-8")
    with (cfg / "test_groups.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows((r["stem"], r["base"]) for r in rows if r[key] == "test")
    with (cfg / "split_assignment.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num", "orig_name", "base", "subset"])
        w.writerows((r["stem"], r["orig_name"], r["base"], r[key]) for r in sorted(rows, key=lambda r: r["stem"]))
    (dest / "runs").mkdir()
    (dest / "logs").mkdir()

    patch(dest / "train_one.py", "((5962,996,187) if mixed else (2990,996,94))",
          "(%d,%d,%d)" % (c["train"]["images"], c["val"]["images"], batches))
    patch(dest / "run_matrix.py", '(("val",996),("test",998))',
          '(("val",%d),("test",%d))' % (c["val"]["images"], c["test"]["images"]))
    patch(dest / "eval_unified.py", "==(998,2070,996,2057)",
          "==(%d,%d,%d,%d)" % (c["test"]["images"], c["test"]["boxes"], c["val"]["images"], c["val"]["boxes"]))
    patch(dest / "eval_unified.py", OLD_BOOT, NEW_BOOT)

    with (SRC / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        fields = csv.DictReader(f).fieldnames
    runs, evals = manifest_rows(dest, plan, fields)
    with (dest / "run_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(runs)
    with (dest / "eval_runs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(evals[0]))
        w.writeheader()
        w.writerows(evals)
    marker.write_text(json.dumps(dict(split=key, csv_sha256=digest, counts=c, batches_per_epoch=batches,
                                      runs=[r["name"] for r in runs]), indent=2, ensure_ascii=False), encoding="utf-8")
    print("  已创建: 数据集、脚本、%d 行运行清单" % len(runs))
    print("  先试跑一轮: cd %s && python train_one.py %s --pilot" % (dest, runs[0]["run_id"]))


def main():
    apply = "--apply" in sys.argv
    if not SRC.is_dir():
        stop("本脚本要放在 Awork 的上一级文件夹里（当前位置 %s 下没有 Awork）" % HERE)
    rows = load_split()
    digest = hashlib.sha256(CSV.read_bytes()).hexdigest()
    check_source(rows)
    old = Counter(r["old_split"] for r in rows)
    assert (old["train"], old["val"], old["test"]) == (2990, 996, 998)
    for key in PLAN:
        build(key, rows, digest, apply)
    print("\n完成。" + ("排队训练: python run_grouped.py" if apply else "确认无误后加 --apply 再运行一次。"))


if __name__ == "__main__":
    main()
