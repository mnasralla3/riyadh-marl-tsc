"""Record the peak-hour runs behind the demo video, then render it.

usage: python demo/record_runs.py            (from the repository root; about 2 min)
Writes demo/out/olaya_marl_vs_fixed_time.mp4 (needs ffmpeg on the PATH).
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from env import CorridorEnv
from marl import Policy
import env as E
from render_simulation_video import render

OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
NET = os.path.join(ROOT, "net", "corridor_v2.net.xml")
ROU = os.path.join(ROOT, "net", "routes", "test_peak_s0.rou.xml")
H, DRAIN, PER = 3600, 600, 5


def record(ctrl):
    traci = E.traci
    env = CorridorEnv(NET, ROU, horizon=H, seed=0,
                      extra_args=["--fcd-output", f"{OUT}/fcd_{ctrl}.xml", "--device.fcd.period", str(PER),
                                  "--tripinfo-output", f"{OUT}/tripinfo_{ctrl}.xml", "--end", str(H + DRAIN)])
    obs = env.reset()
    tls, sends, halted = {}, {}, {}
    pol = Policy.load(os.path.join(ROOT, "models", "proposed_s0", "ep300.pt")) if ctrl == "proposed" else None
    if ctrl == "fixed":
        for a in env.agents:
            traci.trafficlight.setProgram(a.id, traci.trafficlight.getAllProgramLogics(a.id)[0].programID)
    def snap():
        tls[env.t] = {a.id: traci.trafficlight.getRedYellowGreenState(a.id) for a in env.agents}
        halted[env.t] = sum(traci.lane.getLastStepHaltingNumber(l) for a in env.agents for l in a.in_lanes)
    snap()
    while env.t < H:
        if ctrl == "fixed":
            for _ in range(PER):
                traci.simulationStep(); env.t += 1
        else:
            act, send = pol.act(env, obs)
            sends[env.t] = [i for i, s in send.items() if s]
            obs, _, _ = env.step(act, send)
        snap()
    meta = dict(pos={k: list(map(float, v)) for k, v in env.pos.items()},
                neigh={a.id: a.neigh for a in env.agents}, links={a.id: a.link_in for a in env.agents})
    while traci.simulation.getMinExpectedNumber() > 0 and env.t < H + DRAIN:
        traci.simulationStep(); env.t += 1
    env.close()
    json.dump(dict(tls=tls, sends=sends, halted=halted, meta=meta), open(f"{OUT}/rec_{ctrl}.json", "w"))


if __name__ == "__main__":
    for c in ("proposed", "fixed"):
        record(c); print("recorded", c)
    print(render(OUT, NET, os.path.join(OUT, "olaya_marl_vs_fixed_time.mp4")))
