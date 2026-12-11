"""Watch the Olaya corridor live in the SUMO GUI.

usage: python watch.py [proposed|fixed|maxpressure] [peak|L1|L3|L5] [detector_failure]
  e.g. python watch.py proposed peak 0.3
Find the signals with Locate > Traffic Lights (Shift+T) in the SUMO window.
"""
import os, sys
sys.modules["libsumo"] = None            # the GUI needs TraCI, not libsumo
import traci
import env as E
from env import CorridorEnv

_start = traci.start
def _gui_start(args, **kw):
    args = [os.path.join(os.path.dirname(args[0]), "sumo-gui")] + args[1:]
    return _start(args + ["--start", "--delay", "40", "--quit-on-end"], **kw)
traci.start = _gui_start
E.traci = traci

ctrl = sys.argv[1] if len(sys.argv) > 1 else "proposed"
scen = sys.argv[2] if len(sys.argv) > 2 else "peak"
fault = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
here = os.path.dirname(os.path.abspath(__file__))
env = CorridorEnv(os.path.join(here, "net", "corridor_v2.net.xml"),
                  os.path.join(here, "net", "routes", f"test_{scen}_s0.rou.xml"), horizon=3600, seed=0)
obs = env.reset(fault_p=fault)
print(f"Running {ctrl} on {scen} demand, detector failure {fault:.0%}. Close the window to stop.")
if ctrl == "fixed":
    for a in env.agents:
        traci.trafficlight.setProgram(a.id, traci.trafficlight.getAllProgramLogics(a.id)[0].programID)
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
else:
    pol = None
    if ctrl == "proposed":
        from marl import Policy
        pol = Policy.load(os.path.join(here, "models", "proposed_s0", "ep300.pt"))
    while env.t < 4500 and (env.t < 3600 or traci.simulation.getMinExpectedNumber() > 0):
        act, send = (env.max_pressure(), {}) if pol is None else pol.act(env, obs)
        obs, _, _ = env.step(act, send)
traci.close()
