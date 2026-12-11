"""Evaluate the tuned shared-detector actuated controller on all test scenarios and the fault/noise stress tests.
Writes results/eval_act_tuned.jsonl."""
import glob, json, os
from concurrent.futures import ProcessPoolExecutor
os.environ["ACT_GAP"], os.environ["ACT_MAXG"], os.environ["ACT_APPR"] = "1.0", "90", "2.0"
from eval_all import STRESS, task

if __name__ == "__main__":
    tests = sorted(glob.glob("net/routes/test_*.rou.xml"))
    st = [t for t in tests if "L3" in t or "peak" in t]
    tasks = [("actuated_det", "actuated_tuned", r, STRESS[0]) for r in tests]
    tasks += [("actuated_det", "actuated_tuned", r, s) for r in st for s in STRESS[1:] if s[0].startswith(("fault", "noise", "combined"))]
    with ProcessPoolExecutor(4) as ex, open("results/eval_act_tuned.jsonl", "w") as f:
        for d in ex.map(task, tasks):
            f.write(json.dumps(d) + "\n")
