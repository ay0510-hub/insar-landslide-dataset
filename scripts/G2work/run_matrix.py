"""Run the local tier. Keep each job in its own Python process, then export whole-image predictions."""
import csv, datetime, json, os, subprocess, sys, time, traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",YOLO_CONFIG_DIR=str(ROOT/"config"),
                  MPLCONFIGDIR=str(ROOT/"config/mpl"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false")
def note(stage,**extra):
    data=dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),pid=os.getpid(),stage=stage,**extra)
    temp=ROOT/"status.tmp"
    temp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    temp.replace(ROOT/"status.json")
    print(json.dumps(data),flush=True)

def execute(job,stage,args):
    logfile=ROOT/"logs"/f"{job}_{stage}.log"
    with logfile.open("ab") as log:
        proc=subprocess.Popen([sys.executable,"-B","-u",*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        note(stage,job=job,worker=proc.pid,log=str(logfile))
        code=proc.wait()
    if code: raise RuntimeError(f"{job} {stage} exited {code}. See {logfile}")

def predict(row,split,n):
    dest=Path(row["output_dir"])
    target=dest/("eval_"+split)
    if target.exists() and not (target/"summary.json").exists():
        target.rename(dest/(target.name+"_interrupted_"+str(time.time_ns())))
    if not target.exists():
        execute(row["run_id"],split,["insar_tiled_predict.py","--weights",dest/"weights/best.pt",
            "--source",ROOT/"datasets/InSAR/images"/split,"--output",target,"--whole-only","--no-save-images",
            "--imgsz","416","--conf","0.001","--iou","0.7","--max-det","300","--device","0"])
    summary=json.loads((target/"summary.json").read_text(encoding="utf-8"))
    with (target/"predictions.jsonl").open(encoding="utf-8") as f:
        keys=[Path(json.loads(line)["image"]).name for line in f]
    assert summary["images"]==len(keys)==len(set(keys))==n and summary["settings"]["whole_only"]
    assert set(keys)=={p.name for p in (ROOT/"datasets/InSAR/images"/split).glob("*.jpg")}

def run():
    with open("run_manifest.csv",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    failed=[]
    for row in sorted(rows,key=lambda r:r["status"]!="reuse"):
        ident=row["run_id"]
        dest=Path(row["output_dir"])
        try:
            assert dest.parent==ROOT/"runs"
            if not (dest/"DONE.json").is_file():
                assert row["status"]=="pending"
                execute(ident,"train",["train_one.py",ident])
            assert (dest/"weights/best.pt").is_file() and (dest/"DONE.json").is_file()
            for split,n in (("val",988),("test",1008)): predict(row,split,n)
            note("exported",job=ident)
        except Exception:
            traceback.print_exc()
            failed.append(ident)
    if failed:
        note("incomplete",failed=failed)
        return 1
    execute(ROOT.name[0],"evaluation",["eval_unified.py"])
    note("complete",jobs=len(rows))
    return 0
if __name__=="__main__":
    try: sys.exit(run())
    except Exception:
        note("failed",reason=traceback.format_exc())
        raise
