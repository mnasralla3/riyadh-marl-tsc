"""Additional evaluations: optimised fixed-time plans, a 1 s actuated controller on the shared detectors,
undetected (stuck-at) detector faults, message removal at test time, and teleport / 99th-percentile
metrics for every controller in Table 2. Results append to results/eval_rev.jsonl (resumable).

usage: python revision_eval.py [group ...]      groups: rerun fixed_opt act1s_tune act1s stuck nomsg ippo_rand
"""
import glob, json, os, sys, tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "eval_rev.jsonl")
NET = os.path.join(HERE, "net", "corridor_v2.net.xml")
NET_ACT = os.path.join(HERE, "net", "corridor_v2_act.net.xml")
TESTS = sorted(glob.glob(os.path.join(HERE, "net", "routes", "test_*.rou.xml")))
STRESS_TESTS = [t for t in TESTS if "L3" in t or "peak" in t]
PLAN_LEVEL = {"L1": "L1", "L3": "L3", "L5": "L5", "peak": "L5"}   # fixed plans designed on training demand
SEED = 1                                                            # SUMO seed of every published evaluation
STRESS = {"clean": (0, 0, 0, 0), "fault10": (0.1, 0, 0, 0), "fault20": (0.2, 0, 0, 0), "fault30": (0.3, 0, 0, 0),
          "noise20": (0, 0.2, 0, 0), "combined": (0.2, 0.1, 3, 0.3), "nomsg": (0, 0, 0, 1.0)}


def summarise(tripinfo, stats):
    r = ET.parse(tripinfo).getroot()
    T = [(float(t.get("timeLoss")) + float(t.get("departDelay")), float(t.get("waitingTime"))) for t in r.iter("tripinfo")]
    tl, wt = (np.array(c) for c in zip(*T))
    from evaluate import gini
    tp = ET.parse(stats).getroot().find("teleports")
    return dict(completed=int(len(tl)), mean_delay=float(tl.mean()), p95_delay=float(np.percentile(tl, 95)),
                p99_delay=float(np.percentile(tl, 99)), max_wait=float(wt.max()), gini_delay=gini(tl),
                teleports=int(tp.get("total")) if tp is not None else 0,
                teleports_jam=int(tp.get("jam", 0)) if tp is not None else 0)


def make_env(net, routes, extra, stuck):
    from env import CorridorEnv, traci

    class StuckEnv(CorridorEnv):
        """Undetected faults: a failed detector freezes at its reading at a random time in the first
        30 min and keeps reporting that value; its health flag stays at 1, so nothing marks it as failed."""
        def reset(self, **kw):
            o = super().reset(**kw)
            self.t_fail = {a.id: self.rng.uniform(0, 1800, len(a.in_lanes)) for a in self.agents}
            self.frozen = {a.id: {} for a in self.agents}
            return self.observe()

        def _lanes(self, a):
            n = len(a.in_lanes)
            q = np.zeros(n, np.float32); v = np.zeros(n, np.float32); w = np.zeros(n, np.float32)
            bad = self.failed[a.id]
            for i, l in enumerate(a.in_lanes):
                if bad[i] and hasattr(self, "t_fail") and self.t >= self.t_fail[a.id][i]:
                    if i not in self.frozen[a.id]:
                        self.frozen[a.id][i] = (traci.lane.getLastStepHaltingNumber(l), traci.lane.getLastStepVehicleNumber(l),
                                                traci.lane.getWaitingTime(l))
                    q[i], v[i], w[i] = self.frozen[a.id][i]
                else:
                    q[i] = traci.lane.getLastStepHaltingNumber(l)
                    v[i] = traci.lane.getLastStepVehicleNumber(l)
                    w[i] = traci.lane.getWaitingTime(l)
            return q, v, w, np.ones(n, np.float32)            # every detector reports itself healthy

        def actuated(self, max_gap=None, max_green=None, approach=None):
            """Gap-based actuation as in CorridorEnv.actuated, but failed detectors are not known to be failed:
            after its failure time a stuck detector keeps reporting the state it saw then (occupied: constant
            call and extension; empty: no call), and nothing places it on recall."""
            import os as _os
            max_gap = float(_os.environ.get("ACT_GAP", 3.0)) if max_gap is None else max_gap
            max_green = float(_os.environ.get("ACT_MAXG", 50)) if max_green is None else max_green
            approach = float(_os.environ.get("ACT_APPR", 2.0)) if approach is None else approach
            act = {}
            for a in self.agents:
                if a.green_time < 10 or a.pending is not None:
                    act[a.id] = a.cur
                    continue
                ext = np.zeros(len(a.in_lanes), bool); call = np.zeros(len(a.in_lanes), bool)
                for i, l in enumerate(a.in_lanes):
                    if self.failed[a.id][i] and self.t >= self.t_fail[a.id][i]:
                        if i not in self.frozen[a.id]:
                            n = traci.lane.getLastStepVehicleNumber(l)
                            self.frozen[a.id][i] = (traci.lane.getLastStepHaltingNumber(l), n, traci.lane.getWaitingTime(l))
                        call[i] = ext[i] = self.frozen[a.id][i][1] > 0
                        continue
                    L = traci.lane.getLength(l)
                    for v in traci.lane.getLastStepVehicleIDs(l):
                        call[i] = True
                        sp = traci.vehicle.getSpeed(v)
                        if sp > approach and (L - traci.vehicle.getLanePosition(v)) / sp <= max_gap + 2.0:
                            ext[i] = True
                            break
                served = a.phase_lanes[a.cur]
                if a.green_time < max_green and served and ext[served].any():
                    act[a.id] = a.cur
                    continue
                nxt = a.cur
                for s_ in range(1, len(a.greens)):
                    k = (a.cur + s_) % len(a.greens)
                    if a.phase_lanes[k] and call[a.phase_lanes[k]].any():
                        nxt = k
                        break
                act[a.id] = nxt
            return act

        def max_pressure(self):
            act = {}
            for a in self.agents:
                if a.green_time < 10:
                    act[a.id] = a.cur; continue
                q = self._lanes(a)[0]
                qin = {l: q[i] for i, l in enumerate(a.in_lanes)}
                best, bk = -1e9, a.cur
                for k, pairs in enumerate(a.phase_out):
                    p = sum(qin[i] - traci.lane.getLastStepHaltingNumber(o) for i, o in pairs)
                    if p > best:
                        best, bk = p, k
                act[a.id] = bk
            return act

    cls = StuckEnv if stuck else CorridorEnv
    return cls(net, routes, horizon=3600, seed=SEED, extra_args=extra), traci


def run(ctrl, routes, stress="clean", policy=None, stuck=False, act=None, dt=5, horizon=3600, drain=900):
    sf, ns, dl, ls = STRESS.get(stress, (0, 0, 0, 0))
    if stress.startswith("stuck"):
        sf = float(stress[5:]) / 100
    tmp = tempfile.mkdtemp(); ti, st = os.path.join(tmp, "ti.xml"), os.path.join(tmp, "st.xml")
    extra = ["--tripinfo-output", ti, "--statistic-output", st, "--end", str(horizon + drain)]
    net = NET_ACT if ctrl == "actuated" else NET
    if ctrl == "fixed_opt":
        lvl = PLAN_LEVEL[os.path.basename(routes).split("_")[1]]
        extra += ["-a", f"{HERE}/net/plans/webster_{lvl}.add.xml,{HERE}/net/plans/coord_{lvl}.add.xml"]
    env, traci = make_env(net, routes, extra, stuck)
    obs = env.reset(fault_p=sf, noise=ns, v2x_delay=int(dl), v2x_loss=ls)
    if ctrl in ("fixed", "actuated", "fixed_opt"):
        for a in env.agents:
            progs = traci.trafficlight.getAllProgramLogics(a.id)
            pid = "a" if ctrl == "fixed_opt" else progs[0].programID
            traci.trafficlight.setProgram(a.id, pid)
        while env.t < horizon + drain and (env.t < horizon or traci.simulation.getMinExpectedNumber() > 0):
            traci.simulationStep(); env.t += 1
    else:
        while env.t < horizon + drain and (env.t < horizon or traci.simulation.getMinExpectedNumber() > 0):
            if ctrl == "maxpressure":
                a_, s_ = env.max_pressure(), {}
            elif ctrl == "actuated_det":
                a_, s_ = env.actuated(*act), {}
            else:
                a_, s_ = policy.act(env, obs)
            obs, _, _ = env.step(a_, s_, dt)
    left = traci.simulation.getMinExpectedNumber(); sent = env.n_sent
    env.close()
    res = summarise(ti, st)
    res["unfinished"] = int(left)
    res["msgs_per_agent_min"] = 60.0 * sent / max(1, len(env.agents)) / max(1, env.t)
    return res


def task(t):
    group, label, ctrl, routes, stress, extra = t
    pol = None
    if ctrl.endswith(".pt"):
        from marl import Policy
        pol = Policy.load(ctrl); ctrl = "rl"
    res = run(ctrl, routes, stress, pol, stuck=stress.startswith("stuck"), act=extra.get("act"), dt=extra.get("dt", 5))
    return dict(group=group, controller=label, scenario=os.path.basename(routes)[:-8], stress=stress,
                params=extra, res=res)


def model(run_name):
    for d in (os.path.join(HERE, "models", run_name), os.path.join(HERE, "runs_rev", run_name)):
        for ep in ("ep300.pt", "ep600.pt"):
            if os.path.exists(os.path.join(d, ep)):
                return os.path.join(d, ep)
    raise FileNotFoundError(run_name)


ACT1S = json.load(open(os.path.join(HERE, "results", "act1s_best.json"))) if os.path.exists(os.path.join(HERE, "results", "act1s_best.json")) else None


def tasks_for(group):
    L = []
    seeds = (0, 1, 2)
    if group == "rerun":
        ctrls = [("fixed", "fixed", {}), ("actuated", "actuated", {}), ("maxpressure", "maxpressure", {}),
                 ("actuated_det", "actuated_tuned", dict(act=[1.0, 90, 2.0]))]
        ctrls += [(model(f"{m}_s{s}"), f"{m}_s{s}", {}) for m in ("ippo", "fullcomm", "proposed") for s in seeds]
        L = [(group, lab, c, r, "clean", ex) for c, lab, ex in ctrls for r in TESTS]
    elif group == "fixed_opt":
        L = [(group, "fixed_opt", "fixed_opt", r, "clean", {}) for r in TESTS]
    elif group == "act1s_tune":
        tr = [os.path.join(HERE, "net", "routes", f) for f in ("train_L3_s0.rou.xml", "train_L5_s0.rou.xml")]
        L = [(group, f"act1s_g{g}_m{m}", "actuated_det", r, "clean", dict(act=[g, m, 2.0], dt=1))
             for g in (2.0, 3.0, 4.0) for m in (40, 60, 90) for r in tr]
    elif group == "act1s":
        ex = dict(act=ACT1S["act"], dt=1)
        L = [(group, "actuated_1s", "actuated_det", r, "clean", ex) for r in TESTS]
        L += [(group, "actuated_1s", "actuated_det", r, "fault30", ex) for r in STRESS_TESTS]
    elif group == "stuck":
        ctrls = [("maxpressure", "maxpressure", {})]
        if ACT1S:
            ctrls.append(("actuated_det", "actuated_1s", dict(act=ACT1S["act"], dt=1)))
        ctrls += [(model(f"{m}_s{s}"), f"{m}_s{s}", {}) for m in ("ippo", "fullcomm", "proposed") for s in seeds]
        L = [(group, lab, c, r, "stuck30", ex) for c, lab, ex in ctrls for r in STRESS_TESTS]
    elif group == "nomsg":
        L = [(group, f"{m}_s{s}", model(f"{m}_s{s}"), r, "nomsg", {}) for m in ("proposed", "fullcomm", "abl_lam0")
             for s in seeds for r in STRESS_TESTS]
    elif group == "ippo_rand":
        L = [(group, f"ippo_rand_s{s}", model(f"ippo_rand_s{s}"), r, "clean", {}) for s in seeds for r in TESTS]
        L += [(group, f"ippo_rand_s{s}", model(f"ippo_rand_s{s}"), r, st, {}) for s in seeds for r in STRESS_TESTS
              for st in ("fault10", "fault20", "fault30", "noise20", "combined", "stuck30")]
    return L


if __name__ == "__main__":
    groups = sys.argv[1:] or ["rerun", "fixed_opt"]
    seen = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l); seen.add((d["group"], d["controller"], d["scenario"], d["stress"]))
    todo = [t for g in groups for t in tasks_for(g) if (t[0], t[1], os.path.basename(t[3])[:-8], t[4]) not in seen]
    print(len(todo), "evaluations", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("PAR", "2"))) as ex, open(OUT, "a") as f:
        for i, d in enumerate(ex.map(task, todo)):
            f.write(json.dumps(d) + "\n"); f.flush()
            print(i, d["group"], d["controller"], d["scenario"], d["stress"], round(d["res"]["mean_delay"], 1),
                  "tp", d["res"]["teleports"], flush=True)
