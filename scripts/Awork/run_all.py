"""Single-GPU queue, A then B. Safe to start again after interruption."""
from pathlib import Path
import ctypes, datetime, json, msvcrt, os, subprocess, sys

a=Path(__file__).resolve().parent
b=a.parent/"Bwork"
lock=(a/"logs/queue.lock").open("a+b")
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
os.environ["PYTHONUTF8"]="1"
state=ctypes.windll.kernel32.SetThreadExecutionState
state(0x80000001)
codes={}
def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
try:
    for root in (a,b):
        (root/"status.json").write_text(json.dumps(dict(stage="queued",queue_pid=os.getpid(),time=stamp()),indent=2))
    for root in (a,b):
        print(stamp(),root,"start",flush=True)
        with (root/"logs/matrix.log").open("ab") as file:
            codes[root.name]=subprocess.call([sys.executable,"-B","-u","run_matrix.py"],cwd=root,stdout=file,stderr=subprocess.STDOUT)
        print(stamp(),root,"exit",codes[root.name],flush=True)
finally:
    state(0x80000000)
    lock.close()
sys.exit(int(any(codes.values())))
