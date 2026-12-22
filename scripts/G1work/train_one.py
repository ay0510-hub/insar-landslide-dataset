"""Train one manifest entry in an isolated process."""
import csv, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/"config"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
                  MPLCONFIGDIR=str(ROOT/"config/mpl"),PYTHONDONTWRITEBYTECODE="1")
from ultralytics import YOLO
import spatial_loss
from spatial_loss import NICSLTrainer, NICSLoss

def main():
    start=time.monotonic()
    with open("run_manifest.csv",encoding="utf-8") as f:
        row=next(r for r in csv.DictReader(f) if r["run_id"]==sys.argv[1])
    pilot="--pilot" in sys.argv
    mixed=row["tier"]=="B"
    spatial=row["variant"].startswith("spatial")
    assert row["status"]=="pending" and (spatial or row["variant"]=="base")
    flags={k:row[k]=="1" for k in ("use_iso","use_color","use_protect")} if spatial else {}
    if spatial:
        spatial_loss.CONFIG.update(lam=float(row["lam"]),tau=float(row["tau"]),**flags)
    dest=(ROOT/"pilot"/row["name"]) if pilot else Path(row["output_dir"])
    assert dest.parent==ROOT/("pilot" if pilot else "runs")
    args=dict(data=row["data_yaml"],epochs=1 if pilot else int(row["epochs"]),seed=int(row["seed"]),
              close_mosaic=0 if pilot else int(row["close_mosaic"]),warmup_epochs=float(row["extra_args"].split("=")[1]),
              patience=0 if int(row["epochs"])==200 else 100,batch=32,imgsz=416,workers=0,device=0,amp=False,deterministic=True,optimizer="auto",
              hsv_h=0.015,hsv_s=0.70,hsv_v=0.40,project=str(dest.parent),name=dest.name,exist_ok=True)
    last=dest/"weights/last.pt"
    if (dest/"DONE.json").exists():
        raise RuntimeError("Completed job")
    if last.exists():
        args=dict(resume=True)
    model=YOLO(str(last if last.exists() else row["weights"]))
    def check(t):
        if getattr(t,"_audited",False): return
        loss=t.model.criterion
        stats=dict(model=type(t.model).__name__,loss=type(loss).__name__,optimizer=type(t.optimizer).__name__,
                   train=len(t.train_loader.dataset),val=len(t.test_loader.dataset),batches=len(t.train_loader),
                   seed=t.args.seed,batch=t.batch_size,imgsz=t.args.imgsz,warmup_epochs=t.args.warmup_epochs,
                   close_mosaic=t.args.close_mosaic,epochs=t.epochs,device=str(t.device),amp=bool(t.amp))
        if spatial:
            stats.update(tau=loss.tau,lam=loss.lambda_grad)
            assert isinstance(loss,NICSLoss) and loss.tau==float(row["tau"]) and loss.lambda_grad==float(row["lam"])
            stats.update({k:bool(getattr(loss,k)) for k in flags}); assert all(stats[k]==v for k,v in flags.items()),stats
        else:
            assert not isinstance(loss,NICSLoss) and (type(loss).__name__=="E2ELoss" or "yolo26" not in Path(row["weights"]).name),stats
        assert (stats["train"],stats["val"],stats["batches"])=={"data.yaml":(2992,1000,94),"data_slice.yaml":(5964,1000,187)}[Path(row["data_yaml"]).name],stats
        assert t.save_dir.resolve()==dest and stats["batch"]==32 and stats["seed"]==int(row["seed"])
        assert stats["optimizer"]=="AdamW" and not stats["amp"],stats
        (dest/"audit.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
        print("VERIFIED",stats,flush=True)
        t._audited=True
    model.add_callback("on_train_batch_end",check)
    model.train(trainer=NICSLTrainer if spatial else None,**args)
    with (dest/"results.csv").open() as f:
        epochs=[int(r["epoch"]) for r in csv.DictReader(f)]
    assert epochs==list(range(1,2 if pilot else int(row["epochs"])+1))
    assert (dest/"weights/best.pt").stat().st_size and (dest/"audit.json").is_file()
    (dest/"DONE.json").write_text(json.dumps(dict(status="pilot" if pilot else "trained",epochs=len(epochs),
            seconds=time.monotonic()-start,run_id=row["run_id"]),indent=2))
if __name__=="__main__":
    main()
