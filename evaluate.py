"""Evaluate a controller on one episode and report network, fairness and communication metrics.

usage: python evaluate.py fixed|actuated|actuated_det|maxpressure|<policy.pt> routes.rou.xml seed [fault_p noise delay loss]
"""
import sys, os, json, tempfile
import numpy as np
import xml.etree.ElementTree as ET
from env import CorridorEnv, traci, DT

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.environ.get("NET", os.path.join(HERE, "net", "corridor_v2.net.xml"))
NET_ACT = NET.replace(".net.xml", "_act.net.xml")


def gini(x):
    x = np.sort(np.asarray(x, float))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def summarise(tripinfo):
    r = ET.parse(tripinfo).getroot()
    T = [(float(t.get("timeLoss")) + float(t.get("departDelay")), float(t.get("waitingTime")),
          float(t.get("duration"))) for t in r.iter("tripinfo")]
    tl, wt, dur = (np.array(c) for c in zip(*T))
    return dict(completed=int(len(tl)), mean_delay=float(tl.mean()), p95_delay=float(np.percentile(tl, 95)),
                mean_travel=float(dur.mean()), mean_wait=float(wt.mean()),
                p95_wait=float(np.percentile(wt, 95)), max_wait=float(wt.max()), gini_delay=gini(tl))


def run(controller, routes, seed, fault_p=0.0, noise=0.0, delay=0, loss=0.0, policy=None, horizon=3600, drain=900):
    tmp = tempfile.mkdtemp()
    ti = os.path.join(tmp, "tripinfo.xml")
    net = NET_ACT if controller == "actuated" else NET
    env = CorridorEnv(net, routes, horizon=horizon, seed=seed,
                      extra_args=["--tripinfo-output", ti, "--end", str(horizon + drain)])
    gate_p, gate_x = [], []
    obs = env.reset(fault_p=fault_p, noise=noise, v2x_delay=int(delay), v2x_loss=loss)
    if controller in ("fixed", "actuated"):
        for a in env.agents:                           # hand control back to the stored programmes
            traci.trafficlight.setProgram(a.id, traci.trafficlight.getAllProgramLogics(a.id)[0].programID)
        while env.t < horizon + drain and (env.t < horizon or traci.simulation.getMinExpectedNumber() > 0):
            traci.simulationStep(); env.t += 1
    else:
        while env.t < horizon + drain and (env.t < horizon or traci.simulation.getMinExpectedNumber() > 0):
            if controller == "maxpressure":
                act, send = env.max_pressure(), {}
            elif controller == "actuated_det":
                act, send = env.actuated(), {}
            else:
                act, send = policy.act(env, obs)
                if hasattr(policy, "last_p"):
                    gate_p.extend(policy.last_p.tolist())
                    gate_x.extend(float(obs[i]["ctx"][2]) for i in env.ids)
            obs, rew, _ = env.step(act, send)
    left = traci.simulation.getMinExpectedNumber()
    sent, dec = env.n_sent, env.n_decisions
    env.close()
    out = summarise(ti)
    out["unfinished"] = int(left)
    out["msgs_per_agent_min"] = 60.0 * sent / max(1, len(env.agents)) / max(1, env.t)
    out["send_rate"] = sent / max(1, dec)
    if len(gate_p) > 10 and np.std(gate_p) > 0 and np.std(gate_x) > 0:
        # does the send probability rise with the change in local state since the last broadcast?
        out["gate_corr"] = float(np.corrcoef(gate_p, gate_x)[0, 1])
        out["gate_p_mean"] = float(np.mean(gate_p)); out["gate_p_sd"] = float(np.std(gate_p))
    return out


if __name__ == "__main__":
    c, routes, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    extra = [float(x) for x in sys.argv[4:8]] + [0, 0, 0, 0]
    pol = None
    if c.endswith(".pt"):
        from marl import Policy
        pol = Policy.load(c)
    res = run(c if pol is None else "rl", routes, seed, extra[0], extra[1], int(extra[2]), extra[3], pol)
    print(json.dumps(res))
