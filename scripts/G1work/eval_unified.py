"""Evaluate whole-image JSONL outputs with local Ultralytics AP and paired image bootstrap."""
import os
from types import SimpleNamespace
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"config"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
                  MPLCONFIGDIR=str(ROOT/"config/mpl"))
import torch
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

AP_VALIDATOR = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
IOU_THRS = np.round(np.arange(0.50, 0.96, 0.05), 2)   # 0.50 ... 0.95，共 10 个
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EPS = 1e-9


# ------------------------------------------------------------------ 数据读取
class Split:
    def __init__(self, labels_dir, images_dir, fixed_size, input_size):
        labels_dir = Path(labels_dir)
        sizes = {}
        if images_dir:
            from PIL import Image
            for p in sorted(Path(images_dir).iterdir()):
                if p.suffix.lower() in IMG_EXT:
                    with Image.open(p) as im:
                        sizes[p.stem] = im.size            # (W, H)
        elif fixed_size:
            for p in sorted(labels_dir.glob("*.txt")):
                sizes[p.stem] = (fixed_size, fixed_size)
        else:
            raise SystemExit("需要 --images-* 目录，或用 --fixed-size 指定统一边长")
        if not sizes:
            raise SystemExit("没有找到图像或标注文件: %s" % (images_dir or labels_dir))
        self.stems = sorted(sizes)
        self.sizes = sizes
        self.index = {s:i for i,s in enumerate(self.stems)}
        self.n = len(self.stems)
        self.gt, self.small = [], []
        for s in self.stems:
            W, H = sizes[s]
            boxes = []
            f = labels_dir / (s + ".txt")
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                v = line.split()
                if not v: continue
                if len(v)!=5 or float(v[0])!=0: raise ValueError(f)
                cx, cy, w, h = map(float,v[1:])
                boxes.append([(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H])
            b = np.asarray(boxes, dtype=np.float64).reshape(-1,4)
            self.gt.append(b)
            self.small.append((b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])/(W*H) < (32/input_size)**2)
        self.ngt_img = np.array([len(b) for b in self.gt], dtype=np.float64)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


class RunEval:
    """一次训练在一个子集上的匹配结果。"""

    def __init__(self, json_path, split):
        path = Path(json_path)
        summary = json.loads((path.parent/"summary.json").read_text(encoding="utf-8"))
        settings = summary["settings"]
        assert settings["whole_only"] and settings["conf"]==0.001 and settings["imgsz"]==416
        assert settings["iou"]==0.7 and settings["max_det"]==300 and summary["images"]==split.n
        per_img = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                stem = Path(rec["image"]).stem
                i = split.index[stem]
                if i in per_img or split.sizes[stem]!=(rec["width"],rec["height"]) or rec["views"]!=1:
                    raise ValueError((path,stem))
                boxes = []
                for x,y,x2,y2,score,cls in rec["boxes_xyxy_conf_cls"]:
                    if cls!=0 or x2<=x or y2<=y or not 0<=score<=1 or not np.isfinite([x,y,x2,y2]).all():
                        raise ValueError((path,stem))
                    boxes.append((score,x,y,x2,y2))
                per_img[i]=boxes
        if len(per_img)!=split.n: raise ValueError(f"Incomplete predictions in {path}")
        correct = []
        scores, imgs, tps = [], [], []
        g_im, g_small, g_ms = [], [], []
        T = len(IOU_THRS)
        for i in range(split.n):
            gt = split.gt[i]
            G = len(gt)
            ms = np.full(G, -1.0)                           # IoU 0.50 下匹配到该标注的预测置信度
            arr = np.asarray(sorted(per_img.get(i, []), key=lambda r: -r[0]), dtype=np.float64).reshape(-1, 5)
            P = len(arr)
            tp = np.zeros((P, 1), dtype=bool)
            if P and G:
                overlap = box_iou(torch.tensor(gt,dtype=torch.float32),torch.tensor(arr[:,1:],dtype=torch.float32))
                correct.append(BaseValidator.match_predictions(
                    AP_VALIDATOR, torch.zeros(P), torch.zeros(G,dtype=torch.long), overlap).numpy())
            else:
                correct.append(np.zeros((P,T),dtype=bool))
            if P and G:
                ious = iou_matrix(arr[:, 1:5], gt).tolist()
                for ti, thr in enumerate([0.50]):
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
            scores.append(arr[:, 0]); imgs.append(np.full(P, i)); tps.append(tp)
            g_im.append(np.full(G, i)); g_small.append(split.small[i]); g_ms.append(ms)
        s = np.concatenate(scores) if scores else np.zeros(0)
        order = np.argsort(-s, kind="stable")
        self.ap_tp = np.concatenate(correct)
        self.ap_conf = s
        self.ap_im = np.concatenate(imgs).astype(int)
        self.s = s[order]
        self.im = np.concatenate(imgs).astype(int)[order]
        self.tp = np.concatenate(tps)[order]
        self.g_im = np.concatenate(g_im).astype(int)
        self.g_small = np.concatenate(g_small).astype(bool)
        self.g_ms = np.concatenate(g_ms)
        self.split = split

    # --- AP（可带图像权重，用于自助法） ---
    def ap(self, w=None):
        sp = self.split
        reps = np.ones(len(self.ap_conf),dtype=int) if w is None else w[self.ap_im].astype(int)
        ngt = int(sp.ngt_img.sum() if w is None else w @ sp.ngt_img)
        if ngt==0 or not reps.sum(): return np.zeros(len(IOU_THRS))
        tp = np.repeat(self.ap_tp, reps, axis=0)
        scores = np.repeat(self.ap_conf, reps)
        return ap_per_class(tp, scores, np.zeros(len(tp)), np.zeros(ngt), plot=False)[5][0]

    # --- 给定阈值下逐图的 TP、FP（IoU 0.50） ---
    def per_image_counts(self, thr):
        m = self.s >= thr - 1e-12
        n = self.split.n
        tp = np.bincount(self.im[m], weights=self.tp[m, 0].astype(float), minlength=n)
        fp = np.bincount(self.im[m], weights=(~self.tp[m, 0]).astype(float), minlength=n)
        return tp, fp

    # --- 达到目标召回率所需的阈值（IoU 0.50） ---
    def thr_for_recall(self, target, w=None):
        sp = self.split
        w = np.ones(sp.n) if w is None else w
        ngt = float((w * sp.ngt_img).sum())
        if ngt <= 0 or len(self.s) == 0:
            return float("nan")
        ctp = np.cumsum(self.tp[:, 0] * w[self.im])
        need = math.ceil(target * ngt - EPS)
        k = int(np.searchsorted(ctp, need - EPS, side="left"))
        if k >= len(self.s):
            return float("nan")
        return float(self.s[k])


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else float("nan")
    r = tp / (tp + fn) if tp + fn > 0 else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else float("nan")
    return p, r, f


def ci(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="eval_runs.csv")
    ap.add_argument("--labels-test", default="datasets/InSAR/labels/test")
    ap.add_argument("--images-test", default="datasets/InSAR/images/test")
    ap.add_argument("--labels-val", default="datasets/InSAR/labels/val")
    ap.add_argument("--images-val", default="datasets/InSAR/images/val")
    ap.add_argument("--fixed-size", type=int, default=0, help="所有图同为该边长时可不给图像目录")
    ap.add_argument("--input-size", type=int, default=416)
    ap.add_argument("--fixed-conf", type=float, nargs="+", default=[0.25, 0.45])
    ap.add_argument("--matched-recall", type=float, nargs="+", default=[0.90])
    ap.add_argument("--val-recall-targets", type=float, nargs="+", default=[0.90, 0.92, 0.94])
    ap.add_argument("--small-conf", type=float, default=0.45)
    ap.add_argument("--boot", type=int, default=2000, help="固定阈值类计数的自助法次数")
    ap.add_argument("--boot-ap", type=int, default=300, help="AP 和同召回口径的自助法次数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="evaluation")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(a.runs, newline="", encoding="utf-8-sig") as f:
        runs = [r for r in csv.DictReader(f) if r.get("test_json")]

    if not 0 <= a.boot_ap <= a.boot: raise ValueError("Expected boot >= boot_ap >= 0")
    if ROOT.name=="Bwork":
        other = ROOT.parent/"Awork"
        def eval_snapshot(folder):
            with (folder/"config/data_snapshot.csv").open(encoding="utf-8") as f:
                return [r for r in csv.reader(f) if "/val/" in r[0] or "/test/" in r[0]]
        assert eval_snapshot(ROOT)==eval_snapshot(other)
        with (other/"eval_runs.csv").open(encoding="utf-8-sig") as f:
            refs=[r for r in csv.DictReader(f) if r["group"]=="y26n_base_rand" and r["seed"] in {x["seed"] for x in runs}]
        runs=refs+runs
    keys = {(r["group"],r["seed"]) for r in runs}
    assert len(keys)==len(runs) and runs
    for r in runs:
        assert not r["baseline_group"] or (r["baseline_group"],r["seed"]) in keys
        for key in ("test_json","val_json"):
            if not Path(r[key]).is_file(): raise FileNotFoundError(r[key])

    test = Split(a.labels_test, a.images_test, a.fixed_size, a.input_size)
    val = Split(a.labels_val, a.images_val, a.fixed_size, a.input_size) if a.labels_val else None
    print("测试集: %d 张图, %d 个标注框" % (test.n, int(test.ngt_img.sum())))

    assert (test.n,int(test.ngt_img.sum()),val.n,int(val.ngt_img.sum()))==(992,2096,1000,2080)
    rng = np.random.default_rng(a.seed)
    _grp = dict(csv.reader((ROOT/"config/test_groups.csv").open(encoding="utf-8")))
    _ids = sorted({_grp[s] for s in test.stems})
    _gi = np.array([_ids.index(_grp[s]) for s in test.stems])
    W = rng.multinomial(len(_ids), np.full(len(_ids), 1.0 / len(_ids)), size=a.boot)[:, _gi].astype(float)
    Wap = W[: a.boot_ap]
    ngt_b = W @ test.ngt_img
    ngt_all = float(test.ngt_img.sum())

    per_run, op_rows, boots = [], [], {}
    for r in runs:
        tj = Path(r["test_json"])
        print("评估 %s" % r["name"])
        R = RunEval(tj, test)
        B = {}                                              # 自助法样本，供成对差值复用
        apv = R.ap()
        apb = np.array([R.ap(w) for w in Wap]) if a.boot_ap else np.zeros((0, len(IOU_THRS)))
        vals = {"AP50": apv[0], "AP75": apv[5], "mAP50_95": apv.mean()}
        if a.boot_ap:
            B["AP50"], B["AP75"], B["mAP50_95"] = apb[:, 0], apb[:, 5], apb.mean(axis=1)

        def add_point(protocol, setting, thr, tag, boot_counts=True):
            if not np.isfinite(thr):
                for prefix in ("FP@", "FN@", "R@"):
                    vals[prefix + tag] = float("nan")
                source=V if protocol=="val_selected" else R
                return dict(run=r["name"],group=r["group"],seed=r["seed"],protocol=protocol,setting=setting,
                            status="unreachable",maximum_source_recall=source.tp[:,0].sum()/source.split.ngt_img.sum())
            tp_i, fp_i = R.per_image_counts(thr)
            tp, fp = float(tp_i.sum()), float(fp_i.sum())
            fn = ngt_all - tp
            p, rc, f1 = prf(tp, fp, fn)
            row = dict(run=r["name"], group=r["group"], seed=r["seed"], protocol=protocol, setting=setting,
                       status="ok", threshold=float(thr), TP=int(tp), FP=int(fp), FN=int(fn),
                       P=p, R=rc, F1=f1, FP_per_image=fp / test.n)
            if boot_counts and a.boot:
                fpb = W @ fp_i
                fnb = ngt_b - W @ tp_i
                row["FP_lo"], row["FP_hi"] = ci(fpb)
                row["FN_lo"], row["FN_hi"] = ci(fnb)
                B["FP@" + tag], B["FN@" + tag] = fpb, fnb
            vals["FP@" + tag], vals["FN@" + tag] = fp, fn
            vals["R@" + tag] = rc
            return row

        for t in a.fixed_conf:
            op_rows.append(add_point("fixed_conf", "t=%.2f" % t, t, "conf%.2f" % t))

        for tr in a.matched_recall:
            thr = R.thr_for_recall(tr)
            tag = "testR%.2f" % tr
            row = add_point("matched_test_recall", "R=%.2f" % tr, thr, tag, boot_counts=False)
            if a.boot_ap and np.isfinite(thr):              # 每次重采样重新对齐召回率
                fpb = []
                for w in Wap:
                    tb = R.thr_for_recall(tr, w)
                    if not np.isfinite(tb):
                        fpb.append(float("nan"))
                        continue
                    m = R.s >= tb - 1e-12
                    fpb.append(float((w[R.im[m]] * (~R.tp[m, 0])).sum()))
                row["FP_lo"], row["FP_hi"] = ci(fpb)
                B["FP@" + tag] = np.asarray(fpb)
            op_rows.append(row)

        vj = Path(r["val_json"]) if r.get("val_json") else None
        if val is not None and vj is not None and vj.exists():
            V = RunEval(vj, val)
            for tr in a.val_recall_targets:
                thr = V.thr_for_recall(tr)
                op_rows.append(add_point("val_selected", "valR=%.2f" % tr, thr, "valR%.2f" % tr))

        hit = R.g_ms >= a.small_conf - 1e-12
        sm = R.g_small
        vals["R_small@%.2f" % a.small_conf] = float(hit[sm].mean()) if sm.any() else float("nan")
        vals["R_other@%.2f" % a.small_conf] = float(hit[~sm].mean()) if (~sm).any() else float("nan")

        if a.boot:
            for tag,mask in (("small",sm),("other",~sm)):
                n=W @ np.bincount(R.g_im[mask],minlength=test.n)
                h=W @ np.bincount(R.g_im[mask & hit],minlength=test.n)
                B[f"R_{tag}@{a.small_conf:.2f}"]=np.divide(h,n,out=np.full_like(h,np.nan),where=n>0)
        row = dict(run=r["name"], group=r["group"], seed=r["seed"], n_images=test.n,
                   n_gt=int(ngt_all), n_small_gt=int(sm.sum()), n_pred=len(R.s))
        row.update(vals)
        for k in ("AP50", "AP75", "mAP50_95"):
            if k in B:
                row[k + "_lo"], row[k + "_hi"] = ci(B[k])
        per_run.append(row)
        boots[r["name"]] = (r, vals, B)

    if not per_run:
        raise SystemExit("没有可评估的行：请检查 eval_runs.csv 中的 test_json 路径")

    def write(name, rows):
        cols = []
        for x in rows:
            for k in x:
                if k not in cols:
                    cols.append(k)
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for x in rows:
                w.writerow({k: (round(v, 6) if k!="threshold" and isinstance(v, float) else v) for k, v in x.items()})
        print("已写出 %s (%d 行)" % (out / name, len(rows)))

    write("metrics_per_run.csv", per_run)
    write("operating_points.csv", op_rows)

    # 与同种子基线的成对差值（本行减基线）
    by_gs = {(r["group"], r["seed"]): n for n, (r, _, _) in boots.items()}
    diffs = []
    for n, (r, vals, B) in boots.items():
        bg = (r.get("baseline_group") or "").strip()
        if not bg or (bg, r["seed"]) not in by_gs:
            continue
        bn = by_gs[(bg, r["seed"])]
        _, bvals, BB = boots[bn]
        for k, v in vals.items():
            if k not in bvals or not np.isfinite(v) or not np.isfinite(bvals[k]):
                continue
            d = dict(run=n, baseline_run=bn, group=r["group"], seed=r["seed"], metric=k, diff=v - bvals[k])
            if k in B and k in BB and len(B[k]) == len(BB[k]):
                d["lo"], d["hi"] = ci(B[k] - BB[k])
            diffs.append(d)
    if diffs:
        write("paired_diff.csv", diffs)
        pairs=defaultdict(list)
        for d in diffs: pairs[(d["group"],d["metric"])].append(d["diff"])
        write("paired_summary.csv",[dict(group=g,metric=k,n_pairs=len(v),mean_diff=float(np.mean(v)),
             std_diff=float(np.std(v,ddof=1)) if len(v)>1 else None) for (g,k),v in pairs.items()])

    # 按 group 汇总（跨种子）
    groups = defaultdict(list)
    for row in per_run:
        groups[row["group"]].append(row)
    summ = []
    skip = {"run", "group", "seed", "n_images", "n_gt", "n_small_gt", "n_pred"}
    for g, rows in groups.items():
        for k in rows[0]:
            if k in skip or k.endswith("_lo") or k.endswith("_hi"):
                continue
            v = np.array([x.get(k, float("nan")) for x in rows], dtype=float)
            v = v[~np.isnan(v)]
            if len(v):
                summ.append(dict(group=g, n_runs=len(v), metric=k, mean=float(v.mean()),
                                 std=float(v.std(ddof=1)) if len(v) > 1 else float("nan")))
    write("summary_by_group.csv", summ)


if __name__ == "__main__":
    main()


