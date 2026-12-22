"""Single-GPU queue for the grouped-split folders: G1work, then G2work. Safe to start again after interruption.

    python run_grouped.py              # G1work then G2work
    python run_grouped.py G1work       # only one folder

It takes the same lock as Awork\\run_all.py, so it refuses to start while that queue is still training.
"""
from pathlib import Path
import ctypes, datetime, json, msvcrt, os, subprocess, sys

here = Path(__file__).resolve().parent
names = [a for a in sys.argv[1:] if not a.startswith("-")] or ["G1work", "G2work"]
roots = [here / n for n in names]
for root in roots:
    if not (root / "grouped_split.json").is_file():
        sys.exit("%s 不是 make_grouped_work.py 生成的文件夹" % root)
lock = (here / "Awork" / "logs" / "queue.lock").open("a+b")
try:
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
except OSError:
    sys.exit("Awork 的队列仍在运行（queue.lock 被占用）。等它结束后再启动本脚本。")
os.environ["PYTHONUTF8"] = "1"
state = ctypes.windll.kernel32.SetThreadExecutionState
state(0x80000001)
codes = {}


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


try:
    for root in roots:
        (root / "status.json").write_text(json.dumps(dict(stage="queued", queue_pid=os.getpid(), time=stamp()), indent=2))
    for root in roots:
        print(stamp(), root, "start", flush=True)
        with (root / "logs" / "matrix.log").open("ab") as file:
            codes[root.name] = subprocess.call([sys.executable, "-B", "-u", "run_matrix.py"], cwd=root,
                                               stdout=file, stderr=subprocess.STDOUT)
        print(stamp(), root, "exit", codes[root.name], flush=True)
finally:
    state(0x80000000)
    lock.close()
sys.exit(int(any(codes.values())))
