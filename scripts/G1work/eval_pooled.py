"""Recount false positives against annotations pooled over all versions of a source image.

Run inside a grouped-split work folder after its evaluation has finished:

    cd work/G1work
    python eval_pooled.py

It needs nothing beyond numpy and Pillow and only reads existing files:
    eval_runs.csv, evaluation/operating_points.csv, config/split_assignment.csv,
    datasets/InSAR/{images,labels}/test and each run's eval_test/predictions.jsonl.

Why: the same source image is annotated separately at the +-100, +-80 and +-60 mm/yr color scales,
and the narrower scales carry more boxes. A detection on a +-100 tile at a place that is labeled only in
the +-60 version counts as a false positive in the standard evaluation. Here every such place is found by
mapping the boxes of all other versions into the tile (F versions: unchanged; X versions: reflection about
the anti-diagonal) and a false positive that falls on one is counted separately.

Definitions (per test tile):
  own boxes        the tile's own annotations; matching to them is exactly that of eval_unified.py.
  other location   a group of boxes from other versions of the same source image that corresponds to no own box
                   (correspondence: IoU >= 0.30, or the center of one box lies inside the other).
  FP_other         false positives that overlap an other location with IoU >= 0.50 (also reported for 0.30);
                   each location absorbs at most one prediction, so duplicates stay false positives.
  FP_pooled        FP - FP_other.

Outputs in evaluation/: pooled_per_run.csv, pooled_by_group.csv, pooled_paired.csv.
Rows with scale = all, 100, 80 or 60 give the totals and the breakdown by color-scale setting.
"""
import argparse, csv, json, math, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
EPS = 1e-9
NAME = re.compile(r"^(?P<base>S\d+_\d+_\d+)(?:_(?P<scale>100|80|60)(?P<f>F?)(?P<x>X?))?$")
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
POOL_IOUS = (0.50, 0.30)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def same_place(a, b):
    """Boolean matrix: boxes a[i] and b[j] mark the same target (IoU >= 0.30 or a center inside the other box)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=bool)
    ca = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], 1)
    cb = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    a_in_b = ((ca[:, None, 0] >= b[None, :, 0]) & (ca[:, None, 0] <= b[None, :, 2]) &
              (ca[:, None, 1] >= b[None, :, 1]) & (ca[:, None, 1] <= b[None, :, 3]))
    b_in_a = ((cb[None, :, 0] >= a[:, None, 0]) & (cb[None, :, 0] <= a[:, None, 2]) &
              (cb[None, :, 1] >= a[:, None, 1]) & (cb[None, :, 1] <= a[:, None, 3]))
    return (iou_matrix(a, b) >= 0.30) | a_in_b | b_in_a


def read_norm(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        v = line.split()
        if v:
            rows.append([float(t) for t in v[1:5]])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def to_pixels(norm, width, height, reflect):
    """Normalized cx, cy, w, h -> pixel xyxy in a tile of the given size; reflect = anti-diagonal reflection."""
    if len(norm) == 0:
        return np.zeros((0, 4))
    cx, cy, w, h = norm.T
    if reflect:
        cx, cy, w, h = 1 - cy, 1 - cx, h, w
    return np.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], 1)


def load_test_set():
    with (ROOT / "config/split_assignment.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_base = defaultdict(list)
    for r in rows:
        m = NAME.match(r["orig_name"])
        if not m:
            sys.exit("无法解析原始文件名: %s" % r["orig_name"])
        r["scale"] = m["scale"] or "100"
        r["X"] = bool(m["x"])
        if m["base"] != r["base"]:
            sys.exit("文件名与原图编号不一致: %s" % r["orig_name"])
        by_base[r["base"]].append(r)
    tiles = {}
    check = []
    for base, vers in by_base.items():
        subsets = {v["subset"] for v in vers}
        if len(subsets) != 1:
            sys.exit("原图 %s 的各版本不在同一子集，本脚本只适用于按原图分组的划分" % base)
        if subsets != {"test"}:
            continue
        for v in vers:
            v["norm"] = read_norm(ROOT / "datasets/InSAR/labels/test" / (v["num"] + ".txt"))
        for v in vers:
            with Image.open(ROOT / "datasets/InSAR/images/test" / (v["num"] + ".jpg")) as im:
                width, height = im.size
            own = to_pixels(v["norm"], width, height, False)
            others = [to_pixels(u["norm"], width, height, u["X"] != v["X"]) for u in vers if u is not v]
            pool = np.concatenate(others) if others else np.zeros((0, 4))
            if len(pool) and len(own):
                pool = pool[~same_place(pool, own).any(axis=1)]
            # group the remaining boxes into locations (connected components of same_place)
            comp = [-1] * len(pool)
            if len(pool):
                S = same_place(pool, pool)
                n_comp = 0
                for i in range(len(pool)):
                    if comp[i] >= 0:
                        continue
                    comp[i] = n_comp
                    stack = [i]
                    while stack:
                        j = stack.pop()
                        for k in np.nonzero(S[j])[0]:
                            if comp[k] < 0:
                                comp[k] = n_comp; stack.append(int(k))
                    n_comp += 1
            ids = sorted(set(comp))
            tiles[v["num"]] = dict(scale=v["scale"], base=base, size=(width, height), own=own, pool=pool,
                                   loc=np.array([ids.index(c) for c in comp], dtype=int), n_loc=len(ids))
            # self-check of the reflection: same scale and sign, opposite X flag
            for u in vers:
                if u["scale"] == v["scale"] and u["X"] != v["X"] and len(u["norm"]) == len(v["norm"]) and len(own):
                    check.append(float(iou_matrix(own, to_pixels(u["norm"], width, height, True)).max(axis=1).min()))
    return tiles, check


def read_predictions(path, tiles):
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            stem = Path(rec["image"].replace("\\", "/")).stem
            if stem not in tiles or stem in out or tuple(tiles[stem]["size"]) != (rec["width"], rec["height"]):
                raise ValueError("预测文件与测试集不一致: %s %s" % (path, stem))
            arr = np.asarray([(b[4], b[0], b[1], b[2], b[3]) for b in rec["boxes_xyxy_conf_cls"]], dtype=np.float64)
            arr = arr.reshape(-1, 5)
            out[stem] = arr[np.argsort(-arr[:, 0], kind="stable")]
    if len(out) != len(tiles):
        raise ValueError("预测不完整: %s" % path)
    return out


def match_run(preds, tiles):
    """Per tile: score, own-box match flag (as in eval_unified.py), and best IoU with every other location."""
    res = {}
    for stem, t in tiles.items():
        arr = preds[stem]
        P, G = len(arr), len(t["own"])
        tp = np.zeros(P, dtype=bool)
        if P and G:
            ious = iou_matrix(arr[:, 1:5], t["own"])
            taken = np.zeros(G, dtype=bool)
            for p in range(P):
                if taken.all():
                    break
                row = np.where(taken | (ious[p] < 0.50 - EPS), -1.0, ious[p])
                g = int(row.argmax())
                if row[g] >= 0:
                    taken[g] = True; tp[p] = True
        loc_iou = np.zeros((P, t["n_loc"]))
        if P and t["n_loc"]:
            full = iou_matrix(arr[:, 1:5], t["pool"])
            for k in range(t["n_loc"]):
                loc_iou[:, k] = full[:, t["loc"] == k].max(axis=1)
        res[stem] = (arr[:, 0], tp, loc_iou)
    return res


def count(res, tiles, thr):
    """Counts at one confidence threshold, per color-scale setting."""
    c = defaultdict(lambda: defaultdict(float))
    for stem, (score, tp, loc_iou) in res.items():
        t = tiles[stem]
        keep = score >= thr - 1e-12
        d = c[t["scale"]]
        d["tiles"] += 1; d["n_gt"] += len(t["own"]); d["other_locations"] += t["n_loc"]
        d["TP"] += int(tp[keep].sum()); d["FP"] += int((~tp[keep]).sum())
        fp_idx = np.nonzero(keep & ~tp)[0]
        for pool_iou in POOL_IOUS:
            taken = np.zeros(t["n_loc"], dtype=bool)
            n = 0
            for p in fp_idx:                                  # descending score: one prediction per location
                if t["n_loc"] == 0:
                    break
                row = np.where(taken | (loc_iou[p] < pool_iou - EPS), -1.0, loc_iou[p])
                k = int(row.argmax())
                if row[k] >= 0:
                    taken[k] = True; n += 1
            d["FP_other_iou%02d" % round(pool_iou * 100)] += n
            if pool_iou == POOL_IOUS[0]:
                d["other_detected"] += n
    tot = defaultdict(float)
    for d in c.values():
        for k, v in d.items():
            tot[k] += v
    c["all"] = tot
    for d in c.values():
        d["FN"] = d["n_gt"] - d["TP"]
        for pool_iou in POOL_IOUS:
            tag = "iou%02d" % round(pool_iou * 100)
            d["FP_pooled_" + tag] = d["FP"] - d["FP_other_" + tag]
    return c


def t_interval(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float("nan"), float("nan")
    half = T975.get(n, 1.96) * v.std(ddof=1) / math.sqrt(n)
    return v.mean() - half, v.mean() + half


def write(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("已写出 %s (%d 行)" % (path, len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="eval_runs.csv")
    ap.add_argument("--out", default="evaluation")
    a = ap.parse_args()
    out = ROOT / a.out
    tiles, check = load_test_set()
    n_other = sum(t["n_loc"] for t in tiles.values())
    print("测试集: %d 张瓦片, %d 个本版本标注框, %d 处只在其他版本中标注的位置" % (
        len(tiles), sum(len(t["own"]) for t in tiles.values()), n_other))
    for s in ("100", "80", "60"):
        sel = [t for t in tiles.values() if t["scale"] == s]
        print("  色标 ±%-3s: %4d 张, %4d 个框, %4d 处其他版本位置" % (s, len(sel), sum(len(t["own"]) for t in sel),
                                                         sum(t["n_loc"] for t in sel)))
    if check:
        print("镜像映射自检: 同档 X 与非 X 版本的框, 最小 IoU 的中位数 %.3f (小框有 1 像素偏差，应在 0.8 以上), 低于 0.5 的比例 %.1f%%" % (
            float(np.median(check)), 100 * float(np.mean(np.array(check) < 0.5))))
        if np.median(check) < 0.7:
            sys.exit("镜像映射与标注不符，已停止，请把这行输出发给我")
    with (ROOT / a.runs).open(encoding="utf-8-sig", newline="") as f:
        runs = [r for r in csv.DictReader(f) if r.get("test_json")]
    with (out / "operating_points.csv").open(encoding="utf-8-sig", newline="") as f:
        ops = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    per_run, mismatch = [], 0
    for r in runs:
        path = Path(r["test_json"])
        if not path.is_file():
            print("跳过（没有预测文件）: %s" % r["name"]); continue
        res = match_run(read_predictions(path, tiles), tiles)
        for o in (x for x in ops if x["run"] == r["name"]):
            c = count(res, tiles, float(o["threshold"]))
            if (int(c["all"]["TP"]), int(c["all"]["FP"])) != (int(float(o["TP"])), int(float(o["FP"]))):
                mismatch += 1
                print("  注意: %s %s %s 的 TP/FP 为 %d/%d，operating_points.csv 中为 %s/%s" % (
                    r["name"], o["protocol"], o["setting"], c["all"]["TP"], c["all"]["FP"], o["TP"], o["FP"]))
            for scale in ("all", "100", "80", "60"):
                d = c[scale]
                per_run.append(dict(run=r["name"], group=r["group"], seed=r["seed"], baseline_group=r["baseline_group"],
                                    protocol=o["protocol"], setting=o["setting"], threshold=o["threshold"], scale=scale,
                                    **{k: int(d[k]) for k in ("tiles", "n_gt", "TP", "FP", "FN", "FP_other_iou50",
                                                              "FP_pooled_iou50", "FP_other_iou30", "FP_pooled_iou30",
                                                              "other_locations", "other_detected")}))
        print("完成 %s" % r["name"])
    if not per_run:
        sys.exit("没有可评估的运行")
    print("与 operating_points.csv 的 TP/FP 核对: %s" % ("全部一致" if not mismatch else "%d 处不一致" % mismatch))
    write(out / "pooled_per_run.csv", per_run)

    metrics = ("FP", "FN", "FP_other_iou50", "FP_pooled_iou50", "FP_other_iou30", "FP_pooled_iou30", "other_detected")
    key = lambda r: (r["group"], r["protocol"], r["setting"], r["scale"])
    groups = defaultdict(list)
    for r in per_run:
        groups[key(r)].append(r)
    by_group = []
    for (g, p, s, sc), rows in groups.items():
        row = dict(group=g, protocol=p, setting=s, scale=sc, n_runs=len(rows), tiles=rows[0]["tiles"],
                   n_gt=rows[0]["n_gt"], other_locations=rows[0]["other_locations"])
        for m in metrics:
            v = np.array([x[m] for x in rows], dtype=float)
            row[m + "_mean"] = round(float(v.mean()), 3)
            row[m + "_sd"] = round(float(v.std(ddof=1)), 3) if len(v) > 1 else ""
        by_group.append(row)
    write(out / "pooled_by_group.csv", by_group)

    index = {(r["group"], r["seed"], r["protocol"], r["setting"], r["scale"]): r for r in per_run}
    paired = []
    for (g, p, s, sc), rows in groups.items():
        base = rows[0]["baseline_group"]
        if not base:
            continue
        pairs = [(x, index.get((base, x["seed"], p, s, sc))) for x in sorted(rows, key=lambda x: int(x["seed"]))]
        pairs = [(x, b) for x, b in pairs if b is not None]
        if not pairs:
            continue
        row = dict(group=g, baseline_group=base, protocol=p, setting=s, scale=sc, n_pairs=len(pairs),
                   seeds=" ".join(x["seed"] for x, _ in pairs))
        for m in metrics:
            d = [x[m] - b[m] for x, b in pairs]
            lo, hi = t_interval(d)
            row[m + "_diff"] = round(float(np.mean(d)), 3)
            row[m + "_lo"] = round(lo, 3) if lo == lo else ""
            row[m + "_hi"] = round(hi, 3) if hi == hi else ""
            row[m + "_per_seed"] = " ".join("%+d" % v for v in d)
        paired.append(row)
    write(out / "pooled_paired.csv", paired)
    print("\n把 evaluation 文件夹里新增的三个 pooled_*.csv 发回即可。")


if __name__ == "__main__":
    main()
