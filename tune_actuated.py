"""Tune the shared-detector actuated controller on TRAINING demand only (no test files).
Writes results/tune_actuated.jsonl. Best setting found: gap 1.0 s, max green 90 s, approach speed 2.0 m/s."""
import itertools, json, os
from concurrent.futures import ProcessPoolExecutor


def one(args):
    gap, maxg, appr, routes = args
    os.environ["ACT_GAP"], os.environ["ACT_MAXG"], os.environ["ACT_APPR"] = str(gap), str(maxg), str(appr)
    from evaluate import run
    r = run("actuated_det", routes, 1, horizon=1800, drain=600)
    return dict(gap=gap, maxg=maxg, appr=appr, routes=os.path.basename(routes), **r)


if __name__ == "__main__":
    routes = ["net/routes/train_L1_s0.rou.xml", "net/routes/train_L3_s0.rou.xml", "net/routes/train_L5_s0.rou.xml"]
    grid = list(itertools.product([1.0, 2.0, 3.0, 5.0], [30, 45, 60, 90], [0.5, 2.0], routes))
    os.makedirs("results", exist_ok=True)
    with ProcessPoolExecutor(4) as ex, open("results/tune_actuated.jsonl", "w") as f:
        for d in ex.map(one, grid):
            f.write(json.dumps(d) + "\n"); f.flush()
