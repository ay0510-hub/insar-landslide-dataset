#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_exclude.py  --  去掉 86 张"名实不符"的图之后重算指标（只读预测结果和标注，不重新训练，不改已有文件）。

背景: S157_1 前缀的 86 幅原图，其 _100FX 文件实际是 ±80 的渲染，配的却是 ±100 的标注
（清单见 tiles_name_rendering_mismatch.csv）。本脚本回答: 去掉这些图，结论是否改变。

放在 work 下运行（tiles_name_rendering_mismatch.csv 放在同一目录）:
    python eval_exclude.py                     # 默认处理 G1work 和 G2work（存在哪个算哪个）
    python eval_exclude.py G1work              # 只处理指定的工作目录
    python eval_exclude.py G2work --list tiles_name_rendering_mismatch.csv

每个工作目录需要已有:
    eval_runs.csv                              name, group, seed, baseline_group, test_json, val_json
    datasets\\InSAR\\images\\{val,test}        图片（读取宽高）
    datasets\\InSAR\\labels\\{val,test}        YOLO 标注
    各次训练的预测文件                         路径取自 eval_runs.csv（predictions.jsonl 或 predictions.json 均可；
                                               相对路径按工作目录解析）

对每次训练，在两套图上用同一段代码各算一遍:
    all       该子集的全部图（应与 evaluation\\metrics_per_run.csv 一致，脚本会自动核对）
    excl      去掉清单中的图（验证集和测试集都去掉；阈值在去掉后的验证集上重新选取）
指标: AP50、AP75、mAP50-95；置信度 0.45 下的 FP、FN、小目标召回率；测试集召回率对齐到 90% 时的 FP；
      按验证集 90% 召回率选阈值时的阈值、FP、FN。匹配规则、AP 的算法与 eval_unified.py 相同。

输出（写入 <工作目录>\\evaluation_excl\\，不覆盖 evaluation\\ 里的任何文件）:
    excl_per_run.csv       每次训练、每套图一行
    excl_by_group.csv      每个 group、每套图的均值和标准差（跨种子）
    excl_paired.csv        与同种子基线的成对差: 均值、95% 置信区间（t 分布）、差值为正的种子数
    excl_only.csv          仅在清单内的测试图上的 TP、FP、FN（两种阈值）
把 evaluation_excl 文件夹发回即可。
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
IOU_THRS = np.round(np.arange(0.50, 0.96, 0.05), 2)
REC_GRID = np.linspace(0.0, 1.0, 101)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EPS = 1e-9
INPUT_SIZE = 416
FIXED_CONF = 0.45
RECALL = 0.90
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
METRICS = ["AP50", "AP75", "mAP50_95", "FP@conf0.45", "FN@conf0.45", "R_small@0.45",
           "FP@testR0.90", "thr@valR0.90", "FP@valR0.90", "FN@valR0.90"]


def stop(msg):
    raise SystemExit("停止: " + msg)


def key_of(stem):
    s = str(stem)
    return int(s) if s.isnumeric() else s


class Split:
    """一个子集的标注；exclude 为要去掉的图（文件名主干的集合），only 为只保留的图。"""

    def __init__(self, labels_dir, images_dir, exclude=(), only=None):
        labels_dir, images_dir = Path(labels_dir), Path(images_dir)
        if not labels_dir.is_dir() or not images_dir.is_dir():
            stop("找不到 %s 或 %s" % (labels_dir, images_dir))
        exclude = set(exclude)
        sizes = {}
        for p in sorted(images_dir.iterdir()):
            if p.suffix.lower() in IMG_EXT and p.stem not in exclude and (only is None or p.stem in only):
                with Image.open(p) as im:
                    sizes[p.stem] = im.size                      # (W, H)
        self.stems = sorted(sizes)
        self.index = {key_of(s): i for i, s in enumerate(self.stems)}
        self.n = len(self.stems)
        self.gt, self.small = [], []
        for s in self.stems:
            W, H = sizes[s]
            boxes = []
            f = labels_dir / (s + ".txt")
            if f.exists():
                for line in f.read_text().splitlines():
                    v = line.split()
                    if len(v) >= 5:
                        cx, cy, w, h = (float(x) for x in v[1:5])
                        boxes.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
            b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
            scale = INPUT_SIZE / max(W, H)
            self.gt.append(b)
            self.small.append((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * scale * scale < 32.0 * 32.0)
        self.ngt_img = np.array([len(b) for b in self.gt], dtype=np.float64)
        self.ngt = float(self.ngt_img.sum())


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def load_predictions(path):
    """预测文件 -> {图的键: [(score, x1, y1, x2, y2), ...]}，只读一次，供两套图共用。

    支持两种格式:
      predictions.jsonl  每行一张图: {"image": 路径, "width": W, "height": H, "boxes_xyxy_conf_cls": [[x1,y1,x2,y2,conf,cls], ...]}
      predictions.json   Ultralytics save_json 的列表: [{"image_id" 或 "file_name", "bbox": [x,y,w,h], "score"}, ...]
    """
    per_img = defaultdict(list)
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return per_img
    if text[0] == "[":                                           # Ultralytics save_json
        for d in json.loads(text):
            k = key_of(Path(str(d["file_name"]).replace("\\", "/")).stem) if d.get("file_name") else key_of(d["image_id"])
            x, y, w, h = d["bbox"]
            per_img[k].append((float(d["score"]), x, y, x + w, y + h))
        return per_img
    for line in text.splitlines():                               # 每行一张图
        if not line.strip():
            continue
        rec = json.loads(line)
        k = key_of(Path(str(rec["image"]).replace("\\", "/")).stem)
        if k in per_img:
            stop("预测文件里同一张图出现两次: %s %s" % (path, k))
        per_img[k] = [(float(b[4]), float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in rec["boxes_xyxy_conf_cls"]]
    return per_img


class RunEval:
    """一次训练在一个子集上的匹配结果（与 eval_unified.py 的规则相同）。"""

    def __init__(self, preds, split):
        scores, tps, g_small, g_ms = [], [], [], []
        T = len(IOU_THRS)
        key = {i: k for k, i in split.index.items()}
        for i in range(split.n):
            gt = split.gt[i]
            G = len(gt)
            ms = np.full(G, -1.0)
            arr = np.asarray(sorted(preds.get(key[i], []), key=lambda r: -r[0]), dtype=np.float64).reshape(-1, 5)
            P = len(arr)
            tp = np.zeros((P, T), dtype=bool)
            if P and G:
                ious = iou_matrix(arr[:, 1:5], gt).tolist()
                for ti, thr in enumerate(IOU_THRS):
                    taken = [False] * G
                    left = G
                    for p in range(P):
                        if left == 0:
                            break
                        row = ious[p]
                        best, bi = -1.0, -1
                        for g in range(G):
                            v = row[g]
                            if not taken[g] and v >= thr - EPS and v > best:
                                best, bi = v, g
                        if bi >= 0:
                            taken[bi] = True
                            left -= 1
                            tp[p, ti] = True
                            if ti == 0:
                                ms[bi] = arr[p, 0]
            scores.append(arr[:, 0]); tps.append(tp); g_small.append(split.small[i]); g_ms.append(ms)
        s = np.concatenate(scores) if scores else np.zeros(0)
        order = np.argsort(-s, kind="stable")
        self.s = s[order]
        self.tp = (np.concatenate(tps) if tps else np.zeros((0, T), dtype=bool))[order]
        self.g_small = np.concatenate(g_small).astype(bool) if g_small else np.zeros(0, dtype=bool)
        self.g_ms = np.concatenate(g_ms) if g_ms else np.zeros(0)
        self.ngt = split.ngt

    def ap(self):
        if self.ngt <= 0 or len(self.s) == 0:
            return np.zeros(len(IOU_THRS))
        ctp = np.cumsum(self.tp, axis=0).astype(float)
        cfp = np.cumsum(~self.tp, axis=0).astype(float)
        rec = ctp / self.ngt
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        env = np.maximum.accumulate(prec[::-1], axis=0)[::-1]
        out = np.zeros(len(IOU_THRS))
        n = len(self.s)
        for j in range(len(IOU_THRS)):
            idx = np.searchsorted(rec[:, j], REC_GRID - EPS, side="left")
            out[j] = np.where(idx < n, env[np.minimum(idx, n - 1), j], 0.0).mean()
        return out

    def counts(self, thr):
        m = self.s >= thr - 1e-12
        tp = float(self.tp[m, 0].sum())
        return tp, float((~self.tp[m, 0]).sum()), self.ngt - tp      # TP, FP, FN

    def thr_for_recall(self, target):
        if self.ngt <= 0 or len(self.s) == 0:
            return float("nan")
        ctp = np.cumsum(self.tp[:, 0])
        need = math.ceil(target * self.ngt - EPS)
        k = int(np.searchsorted(ctp, need - EPS, side="left"))
        return float(self.s[-1]) if k >= len(self.s) else float(self.s[k])


def metrics(test_eval, val_eval):
    apv = test_eval.ap()
    v = {"AP50": apv[0], "AP75": apv[5], "mAP50_95": float(apv.mean())}
    tp, fp, fn = test_eval.counts(FIXED_CONF)
    v["FP@conf0.45"], v["FN@conf0.45"] = fp, fn
    hit = test_eval.g_ms >= FIXED_CONF - 1e-12
    sm = test_eval.g_small
    v["R_small@0.45"] = float(hit[sm].mean()) if sm.any() else float("nan")
    v["FP@testR0.90"] = test_eval.counts(test_eval.thr_for_recall(RECALL))[1]
    if val_eval is not None:
        thr = val_eval.thr_for_recall(RECALL)
        tp, fp, fn = test_eval.counts(thr)
        v["thr@valR0.90"], v["FP@valR0.90"], v["FN@valR0.90"] = thr, fp, fn
    return v


def t_interval(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    h = T975.get(n - 1, 1.96) * d.std(ddof=1) / math.sqrt(n)
    return float(d.mean() - h), float(d.mean() + h)


def write(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("  已写出 %s（%d 行）" % (path, len(rows)))


def resolve(root, p):
    p = Path(str(p).strip().replace("\\", "/"))
    return p if p.is_absolute() else root / p


def process(root, mismatch):
    print("\n==== %s ====" % root)
    runs_csv = root / "eval_runs.csv"
    if not runs_csv.is_file():
        stop("找不到 %s" % runs_csv)
    with runs_csv.open(newline="", encoding="utf-8-sig") as f:
        runs = [r for r in csv.DictReader(f) if (r.get("test_json") or "").strip()]
    data = root / "datasets" / "InSAR"
    sets = {}
    for tag, excl in (("all", ()), ("excl", mismatch)):
        sets[tag] = (Split(data / "labels" / "test", data / "images" / "test", excl),
                     Split(data / "labels" / "val", data / "images" / "val", excl))
    only = Split(data / "labels" / "test", data / "images" / "test", only=mismatch)
    for tag in ("all", "excl"):
        t, v = sets[tag]
        print("  %-4s 测试集 %4d 张图 %4d 个框；验证集 %4d 张图 %4d 个框" % (tag, t.n, int(t.ngt), v.n, int(v.ngt)))
    print("  清单内的测试图 %d 张（%d 个框）；验证集中去掉 %d 张" % (only.n, int(only.ngt), sets["all"][1].n - sets["excl"][1].n))
    if only.n == 0 and sets["all"][1].n == sets["excl"][1].n:
        print("  该目录的验证集和测试集里没有清单中的图，两套结果将完全相同。")

    per_run, only_rows, done = [], [], {}
    for r in runs:
        tj = resolve(root, r["test_json"])
        vj = resolve(root, r["val_json"]) if (r.get("val_json") or "").strip() else None
        if not tj.is_file():
            print("  [跳过] %s: 找不到 %s" % (r["name"], tj))
            continue
        pt = load_predictions(tj)
        pv = load_predictions(vj) if vj is not None and vj.is_file() else None
        if tj.suffix.lower() == ".jsonl":                        # 每行一张图的格式应覆盖该子集的每一张图
            miss = sum(1 for k in sets["all"][0].index if k not in pt)
            if miss:
                print("  [警告] %s: 测试集有 %d 张图在预测文件中没有记录" % (r["name"], miss))
        for tag in ("all", "excl"):
            t, v = sets[tag]
            te = RunEval(pt, t)
            ve = RunEval(pv, v) if pv is not None else None
            m = metrics(te, ve)
            per_run.append(dict(run=r["name"], group=r["group"], seed=r["seed"], tiles=tag, n_images=t.n, n_gt=int(t.ngt), **m))
            done[(r["name"], tag)] = (r, m)
            if tag == "all" and only.n:
                oe = RunEval(pt, only)
                row = dict(run=r["name"], group=r["group"], seed=r["seed"], n_images=only.n, n_gt=int(only.ngt))
                for lab, thr in (("conf0.45", FIXED_CONF), ("valR0.90", m.get("thr@valR0.90", float("nan")))):
                    if thr == thr:
                        tp, fp, fn = oe.counts(thr)
                        row["TP@" + lab], row["FP@" + lab], row["FN@" + lab] = int(tp), int(fp), int(fn)
                only_rows.append(row)
        print("  已评估 %s" % r["name"])
    if not per_run:
        stop("%s 里没有可评估的训练：请检查 eval_runs.csv 的 test_json 路径" % root)

    out = root / "evaluation_excl"
    out.mkdir(exist_ok=True)
    write(out / "excl_per_run.csv", per_run)
    if only_rows:
        write(out / "excl_only.csv", only_rows)

    by = defaultdict(list)
    for row in per_run:
        by[(row["group"], row["tiles"])].append(row)
    summ = []
    for (g, tag), rows in by.items():
        for k in METRICS:
            v = np.array([x.get(k, float("nan")) for x in rows], dtype=float)
            v = v[~np.isnan(v)]
            if len(v):
                summ.append(dict(group=g, tiles=tag, n_runs=len(v), metric=k, mean=float(v.mean()),
                                 std=float(v.std(ddof=1)) if len(v) > 1 else float("nan")))
    write(out / "excl_by_group.csv", summ)

    name_of = {(r["group"], r["seed"]): n for (n, tag), (r, _) in done.items() if tag == "all"}
    pairs = defaultdict(list)
    for (n, tag), (r, m) in done.items():
        bg = (r.get("baseline_group") or "").strip()
        if bg and (bg, r["seed"]) in name_of:
            bm = done[(name_of[(bg, r["seed"])], tag)][1]
            for k in METRICS:
                if k in m and k in bm and m[k] == m[k] and bm[k] == bm[k]:
                    pairs[(r["group"], bg, tag, k)].append(m[k] - bm[k])
    paired = []
    for (g, bg, tag, k), d in pairs.items():
        lo, hi = t_interval(d)
        paired.append(dict(group=g, baseline_group=bg, tiles=tag, metric=k, n_pairs=len(d), mean_diff=float(np.mean(d)),
                           lo=lo, hi=hi, n_positive=int(sum(x > 0 for x in d))))
    if paired:
        write(out / "excl_paired.csv", paired)

    # 核对: "all" 的结果应与 evaluation\metrics_per_run.csv 一致
    ref = root / "evaluation" / "metrics_per_run.csv"
    if ref.is_file():
        with ref.open(newline="", encoding="utf-8-sig") as f:
            old = {x["run"]: x for x in csv.DictReader(f)}
        worst = {}
        for row in per_run:
            if row["tiles"] != "all" or row["run"] not in old:
                continue
            for k in ("AP50", "AP75", "mAP50_95", "FP@conf0.45", "FN@conf0.45", "R_small@0.45", "FP@testR0.90", "FP@valR0.90"):
                try:
                    worst[k] = max(worst.get(k, 0.0), abs(float(old[row["run"]][k]) - float(row[k])))
                except (KeyError, ValueError, TypeError):
                    pass
        if worst:
            bad = {k: v for k, v in worst.items() if v > (1e-4 if k.startswith(("AP", "mAP", "R_")) else 0.5)}
            print("  核对: 全部图上的结果与 evaluation\\metrics_per_run.csv 的最大差值: " +
                  ", ".join("%s %.6g" % kv for kv in worst.items()))
            print("  核对%s。" % ("通过" if not bad else "未通过: %s 的差值超出容许范围，请把屏幕输出一并发回" % ", ".join(bad)))
    else:
        print("  （没有找到 %s，未做核对）" % ref)

    # 屏幕汇总: 每个 group 的 mAP50-95，以及成对差
    print("\n  group                              mAP50-95 全部图     去掉后     差")
    for g in sorted({k[0] for k in by}):
        a = [x["mAP50_95"] for x in by[(g, "all")]]; e = [x["mAP50_95"] for x in by[(g, "excl")]]
        print("  %-34s %8.2f%%  %8.2f%%  %+6.2f" % (g, 100 * np.mean(a), 100 * np.mean(e), 100 * (np.mean(e) - np.mean(a))))
    if paired:
        print("\n  与同种子基线的成对差（mAP50-95，百分点；验证集 90% 召回阈值下的 FP）")
        for (g, bg, tag, k), d in sorted(pairs.items()):
            if k in ("mAP50_95", "FP@valR0.90"):
                lo, hi = t_interval(d)
                s = 100.0 if k == "mAP50_95" else 1.0
                print("  %-34s %-5s %-12s %+7.2f [%+.2f, %+.2f]  n=%d" % (g, tag, k, s * np.mean(d), s * lo, s * hi, len(d)))


def main():
    args = sys.argv[1:]
    lst = HERE / "tiles_name_rendering_mismatch.csv"
    if "--list" in args:
        i = args.index("--list")
        if i + 1 >= len(args):
            stop("--list 后面要给清单文件的路径")
        lst = Path(args[i + 1])
        args = args[:i] + args[i + 2:]
    if not lst.is_file():
        stop("找不到清单 %s（请把 tiles_name_rendering_mismatch.csv 放到本脚本所在目录）" % lst)
    with lst.open(newline="", encoding="utf-8-sig") as f:
        mismatch = {str(r["tile"]).strip().zfill(6) for r in csv.DictReader(f) if (r.get("tile") or "").strip()}
    if not mismatch:
        stop("%s 里没有 tile 列或没有内容" % lst)
    print("清单: %s（%d 张图）" % (lst, len(mismatch)))
    roots = [Path(a) if Path(a).is_absolute() else HERE / a for a in args] or [HERE / d for d in ("G1work", "G2work") if (HERE / d).is_dir()]
    if not roots:
        stop("%s 下没有 G1work 或 G2work；请在命令行给出工作目录" % HERE)
    for root in roots:
        if not root.is_dir():
            stop("找不到工作目录 %s" % root)
        process(root, mismatch)
    print("\n完成。请把各工作目录下的 evaluation_excl 文件夹发回。")


if __name__ == "__main__":
    main()
