"""Train every configuration (3 seeds each), three processes at a time. Resumable."""
import subprocess, sys, os, itertools, time
from concurrent.futures import ThreadPoolExecutor

CONFIGS = {
    "proposed":   ["--comm", "learned", "--beta", "0.5", "--lam", "0.01"],
    "ippo":       ["--comm", "none", "--beta", "0", "--lam", "0", "--no-rand"],
    "ippo_rand":  ["--comm", "none", "--beta", "0", "--lam", "0"],
    "fullcomm":   ["--comm", "always", "--beta", "0.5", "--lam", "0"],
    "abl_nofair": ["--comm", "learned", "--beta", "0", "--lam", "0.01"],
    "abl_norand": ["--comm", "learned", "--beta", "0.5", "--lam", "0.01", "--no-rand"],
    "abl_lam0":   ["--comm", "learned", "--beta", "0.5", "--lam", "0"],
    "abl_lam05":  ["--comm", "learned", "--beta", "0.5", "--lam", "0.05"],
}
EPISODES = int(os.environ.get("EPISODES", "300"))
PAR = int(os.environ.get("PAR", "3"))


def job(cs):
    name, seed = cs
    out = f"runs/{name}_s{seed}"
    os.makedirs(out, exist_ok=True)
    with open(out + "/stdout.txt", "a") as f:
        r = subprocess.run([sys.executable, "marl.py", "--name", name, "--out", out, "--seed", str(seed),
                            "--episodes", str(EPISODES)] + CONFIGS[name], stdout=f, stderr=subprocess.DEVNULL)
    return name, seed, r.returncode


if __name__ == "__main__":
    jobs = [(n, s) for s in range(3) for n in CONFIGS]
    t = time.time()
    with ThreadPoolExecutor(PAR) as ex:
        for name, seed, rc in ex.map(job, jobs):
            print(f"{time.time()-t:7.0f}s done {name} s{seed} rc={rc}", flush=True)
