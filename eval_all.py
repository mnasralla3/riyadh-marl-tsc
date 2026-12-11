"""Evaluate every trained policy and the classical baselines.

Clean tests: 12 held-out demand files (3 levels x 3 seeds + 3 peak profiles).
Stress tests (medium demand L3 and peak, seeds 0-2): detector dropout, noise, V2X delay, V2X loss.
Waits until all training runs have finished. Results append to results/eval.jsonl (resumable).
"""
import glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

N_RUNS = int(os.environ.get("N_RUNS", "21"))
EPISODES = int(os.environ.get("EPISODES", "300"))
OUT = "results/eval.jsonl"

STRESS = [("clean", 0, 0, 0, 0),
          ("fault10", 0.1, 0, 0, 0), ("fault20", 0.2, 0, 0, 0), ("fault30", 0.3, 0, 0, 0),
          ("noise20", 0, 0.2, 0, 0),
          ("delay1", 0, 0, 1, 0), ("delay3", 0, 0, 3, 0), ("delay6", 0, 0, 6, 0),
          ("loss30", 0, 0, 0, 0.3), ("loss50", 0, 0, 0, 0.5),
          ("combined", 0.2, 0.1, 3, 0.3)]


def task(t):
    ctrl, label, routes, stress = t
    from evaluate import run
    from marl import Policy
    pol = Policy.load(ctrl) if ctrl.endswith(".pt") else None
    name, sf, ns, dl, ls = stress
    res = run(ctrl if pol is None else "rl", routes, 1, sf, ns, dl, ls, pol)
    return dict(controller=label, scenario=os.path.basename(routes)[:-8], stress=name, res=res)


def done_runs():
    return [d for d in glob.glob("runs/*_s[0-9]") if os.path.exists(os.path.join(d, f"ep{EPISODES}.pt"))]


if __name__ == "__main__":
    while len(done_runs()) < N_RUNS:
        time.sleep(60)
    os.makedirs("results", exist_ok=True)
    seen = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l); seen.add((d["controller"], d["scenario"], d["stress"]))
    tests = sorted(glob.glob("net/routes/test_*.rou.xml"))
    stress_tests = [t for t in tests if "L3" in t or "peak" in t]
    tasks = []
    ctrls = [("fixed", "fixed"), ("actuated", "actuated"), ("maxpressure", "maxpressure")]
    ctrls += [(os.path.join(d, f"ep{EPISODES}.pt"), os.path.basename(d)) for d in sorted(done_runs())]
    for c, lab in ctrls:
        for r in tests:
            tasks.append((c, lab, r, STRESS[0]))
        if c in ("fixed", "actuated"):
            continue            # programmes do not read our detectors or messages
        for r in stress_tests:
            for s in STRESS[1:]:
                if c == "maxpressure" and s[0].startswith(("delay", "loss")):
                    continue    # MaxPressure does not communicate
                tasks.append((c, lab, r, s))
    tasks = [t for t in tasks if (t[1], os.path.basename(t[2])[:-8], t[3][0]) not in seen]
    print(len(tasks), "evaluations", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("PAR", "3"))) as ex, open(OUT, "a") as f:
        for i, d in enumerate(ex.map(task, tasks)):
            f.write(json.dumps(d) + "\n"); f.flush()
            if i % 25 == 0:
                print(i, d["controller"], d["scenario"], d["stress"], round(d["res"]["mean_delay"], 1), flush=True)
