"""Watches a training run: TensorBoard, a fresh picture and one line of numbers every two minutes.

    python -m rocketcar.monitor             # the newest run
    python -m rocketcar.monitor Drive_s1
"""
import argparse
import json
import sys
import time
from datetime import datetime

from . import paths
from .board import Board
from .data import last, system
from .plots import Results, dashboard, speeds

SECONDS = 120.0


def newest_run() -> str:
    started = {}
    for path in paths.ARTIFACTS.glob("*/meta.json"):
        record = json.loads(path.read_text())
        started[max([record.get("started_unix", 0)] + [b["resumed"] for b in record.get("breaks", [])])] = path.parent.name
    started.pop(0, None)
    if not started:
        sys.exit("No training run yet. Start one with `make train`.")
    return started[max(started)]


def line(r: Results) -> str:
    t = r.t
    memory = system(r.run)
    return (f"{datetime.now():%H:%M}  {t.mean.index[-1] / 1e6:6.2f}M steps  {t.minutes.iloc[-1]:5.1f} min  {last(speeds(r)['smoothed'], 0):6,.0f} steps/s  "
            f"reward {last(t.smooth(t.reward_name, 5)):5.2f}  success {last(t.smooth('Task/Success', 5)):4.0%}  "
            f"difficulty {last(t.get('Curriculum/Difficulty')):.2f}  entropy {last(t.entropy()):5.2f}  KL {last(t.get('Diagnostics/Approx KL')):.3f}  "
            f"expl. var. {last(t.get('Diagnostics/Explained Variance')):.2f}  memory {last(memory['run_memory_gb'], 0):.1f} GB  swap {last(memory['swap_gb'], 0):.1f} GB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?")
    parser.add_argument("--once", action="store_true", help="one picture and one line, without TensorBoard")
    args = parser.parse_args()
    run_id = args.run or newest_run()
    board = None if args.once else Board()
    if board:
        print(f"TensorBoard: {board.address}\nPicture: {paths.ARTIFACTS / run_id / 'plots' / 'live.png'}\nStop with Ctrl-C.", flush=True)
    try:
        while True:
            r = Results(run_id)
            if len(r.t) > 1:
                dashboard(r, "live")
                print(line(r), flush=True)
            else:
                print(f"{datetime.now():%H:%M}  {run_id}: no numbers yet", flush=True)
            if args.once or r.meta.get("ended"):
                break
            time.sleep(SECONDS)
        if r.meta.get("ended"):
            print(f"{run_id} has ended: {r.meta['stopped_because']}", flush=True)
            if board and board.process:
                print("TensorBoard stays open until you press Ctrl-C.", flush=True)
                board.process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if board:
            board.close()


if __name__ == "__main__":
    main()
