"""Second evaluation round.

1. Detector-actuated control (env.actuated, same 5-s grid and fault-prone detectors as the learned
   controllers): 12 clean tests + the fault/noise stress tests.
2. Every learned-messaging policy re-evaluated with messages sampled from the learned gate.
3. `main`: proposed design with no message penalty (abl_lam0), trained on to 600 episodes.
Results append to results/eval2.jsonl (resumable).
"""
import glob, json, os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from eval_all import STRESS, task

PAR = int(os.environ.get("PAR", "4"))
OUT = "results/eval2.jsonl"


def train_main():
    jobs = []
    for s in range(3):
        src, dst = f"runs/abl_lam0_s{s}", f"runs/main_s{s}"
        if not os.path.exists(dst):
            shutil.copytree(src, dst)
        jobs.append(dst)
    procs = []
    for s, d in enumerate(jobs):
        if os.path.exists(os.path.join(d, "ep600.pt")):
            continue
        f = open(os.path.join(d, "stdout.txt"), "a")
        procs.append(subprocess.Popen([sys.executable, "marl.py", "--name", "main", "--out", d, "--seed", str(s),
                                       "--episodes", "600", "--comm", "learned", "--beta", "0.5", "--lam", "0"],
                                      stdout=f, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()
    print("main training done", flush=True)


if __name__ == "__main__":
    train_main()
    seen = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l); seen.add((d["controller"], d["scenario"], d["stress"]))
    tests = sorted(glob.glob("net/routes/test_*.rou.xml"))
    stress_tests = [t for t in tests if "L3" in t or "peak" in t]
    tasks = []
    for r in tests:
        tasks.append(("actuated_det", "actuated_det", r, STRESS[0]))
    for r in stress_tests:
        for s in STRESS[1:]:
            if s[0].startswith(("fault", "noise", "combined")):
                tasks.append(("actuated_det", "actuated_det", r, s))
    runs = sorted(glob.glob("runs/proposed_s*") + glob.glob("runs/abl_lam0_s*") + glob.glob("runs/abl_lam05_s*")
                  + glob.glob("runs/abl_nofair_s*") + glob.glob("runs/abl_norand_s*"))
    ckpts = [(os.path.join(d, "ep300.pt"), os.path.basename(d)) for d in runs]
    ckpts += [(f"runs/main_s{s}/ep600.pt", f"main_s{s}") for s in range(3)]
    for c, lab in ckpts:
        for r in tests:
            tasks.append((c, lab, r, STRESS[0]))
        for r in stress_tests:
            for s in STRESS[1:]:
                tasks.append((c, lab, r, s))
    tasks = [t for t in tasks if (t[1], os.path.basename(t[2])[:-8], t[3][0]) not in seen]
    print(len(tasks), "evaluations", flush=True)
    with ProcessPoolExecutor(PAR) as ex, open(OUT, "a") as f:
        for i, d in enumerate(ex.map(task, tasks)):
            f.write(json.dumps(d) + "\n"); f.flush()
            if i % 25 == 0:
                print(i, d["controller"], d["scenario"], d["stress"], round(d["res"]["mean_delay"], 1), flush=True)
    print("ALL DONE", flush=True)
