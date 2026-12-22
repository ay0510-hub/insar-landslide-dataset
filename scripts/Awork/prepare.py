"""Create local experiment manifests after copying the input snapshots."""
import csv, hashlib, json, shutil
from pathlib import Path
import yaml

root = Path(__file__).resolve().parent
repo = root.parent / "ultralytics-8.4.184"
tier = root.name[0]
full = root / "datasets/InSAR"
train = "images/train"
if tier == "B":
    mix = root / "datasets/InSAR-tiled-320"
    train = mix / "train.txt"
    rows = (repo / "datasets/InSAR-tiled-320/train.txt").read_text(encoding="utf-8-sig").splitlines()
    local = [root / Path(r).relative_to(repo) for r in rows]
    assert len(set(local)) == len(rows) == 5962
    assert set(local) == set((full/"images/train").glob("*.jpg")) | set((mix/"images/train").glob("*.png"))
    train.write_text("".join(p.as_posix()+"\n" for p in local),encoding="utf-8")
    train = train.as_posix()
dataset = root/"config"/"data.yaml"
dataset.write_text(yaml.safe_dump(dict(path=full.as_posix(), train=train, val="images/val", test="images/test",
    nc=1, names=["deformation_anomaly"]),sort_keys=False), encoding="utf-8")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
counts = {}
with (root/"config/data_snapshot.csv").open("w",newline="",encoding="utf-8") as fp:
    w=csv.writer(fp)
    w.writerow(["relative_path","sha256"])
    for folder in sorted((root/"datasets").glob("*/images/*")):
        files=sorted(folder.glob("*.*"))
        assert len(files)==(2972 if folder.parents[1].name.endswith("320") else {"train":2990,"val":996,"test":998}[folder.name])
        counts[folder.relative_to(root).as_posix()]=len(files)
        for image in files:
            label = folder.parents[1]/"labels"/folder.name/(image.stem+".txt")
            for p in (image,label):
                rel = p.relative_to(root)
                if p==label and not p.exists() and not (repo/rel).exists():
                    w.writerow([rel.as_posix(),"absent"])
                    continue
                h = digest(p)
                assert h==digest(repo/rel),rel
                w.writerow([rel.as_posix(),h])
print(counts)
def load(name):
    with (root/"original"/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (root/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
jobs=[r for r in load("run_manifest.csv") if r["tier"]==tier]
assert len(jobs)==(10 if tier=="A" else 3)
for row in jobs:
    dest=root/"runs"/row["name"]
    row.update(project=str(dest.parent),output_dir=str(dest),weights=str(root/"yolo26n.pt"),data_yaml=str(dataset),
               est_minutes="27.68" if tier=="B" else ("36.43" if row["variant"]=="spatial" else "28.96"),
               extra_args="warmup_epochs=1.5" if tier=="B" else "warmup_epochs=3.0")
    if row["status"]=="reuse":
        source=repo/"runs/detect"/{"A01":"InSAR26n/train-5","A06":"mogai8.0"}[row["run_id"]]
        cfg=yaml.safe_load((source/"args.yaml").read_text(encoding="utf-8"))
        for k,v in dict(seed=0,epochs=100,batch=32,imgsz=416,amp=False,workers=0,optimizer="auto",close_mosaic=10,
                        warmup_epochs=3.0,deterministic=True).items():
            assert cfg[k]==v,(k,cfg[k])
        assert len((source/"results.csv").read_text().splitlines())==101
        if not dest.exists(): shutil.copytree(source,dest)
        h=digest(source/"weights/best.pt")
        assert h==digest(dest/"weights/best.pt")
        (dest/"DONE.json").write_text(json.dumps(dict(status="reused",source=str(source),sha256=h),indent=2))
save("run_manifest.csv",jobs)
evals=[]
for row in load("eval_runs.csv"):
    if row["name"][0]!=tier: continue
    for split in ("val","test"):
        row[split+"_json"]=str(root/"runs"/row["name"]/("eval_"+split)/"predictions.jsonl")
    evals.append(row)
save("eval_runs.csv",evals)
print("prepared",tier,len(jobs),digest(root/"yolo26n.pt"))
