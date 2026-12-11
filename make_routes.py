"""Generate demand files.

train_*.rou.xml : 30-min random OD demand at five levels (about 1,640-3,000 veh/h), 4 seeds each
test_*.rou.xml  : 60-min demand at three levels plus a peak profile (ramp up, plateau, ramp down),
                  on held-out seeds
Trips are drawn with SUMO randomTrips (fringe factor 10, so most trips enter and leave at the
corridor boundary, minimum trip length 600 m).
"""
import os, subprocess, sys
import sumo

TOOLS = os.path.join(sumo.SUMO_HOME, "tools")
HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "net", "corridor_v2.net.xml")
OUT = os.path.join(HERE, "net", "routes")


def trips(name, period, seed, end=3600, begin=0):
    out = os.path.join(OUT, name + ".rou.xml")
    subprocess.run([sys.executable, os.path.join(TOOLS, "randomTrips.py"), "-n", NET, "-r", out,
                    "-o", os.path.join(OUT, name + ".trips.xml"), "-b", str(begin), "-e", str(end), "-p", str(period),
                    "--fringe-factor", "10", "--min-distance", "600", "--validate", "--seed", str(seed),
                    "--trip-attributes", 'departLane="best" departSpeed="max"', "--prefix", name + "_"],
                   check=True, capture_output=True)
    return out


def merge(name, parts):
    """Concatenate route files covering consecutive intervals (peak profile)."""
    import xml.etree.ElementTree as ET
    root = ET.Element("routes")
    vs = []
    for p in parts:
        for v in ET.parse(p).getroot():
            vs.append(v)
    vs.sort(key=lambda v: float(v.get("depart", 0)))
    root.extend(vs)
    ET.ElementTree(root).write(os.path.join(OUT, name + ".rou.xml"))


def main():
    os.makedirs(OUT, exist_ok=True)
    levels = {"L1": 2.2, "L2": 1.9, "L3": 1.65, "L4": 1.45, "L5": 1.2}   # mean headway (s) between trips
    for lv, p in levels.items():
        for s in range(4):
            trips(f"train_{lv}_s{s}", p, 100 + s, end=1800)
    for lv in ("L1", "L3", "L5"):
        for s in range(3):
            trips(f"test_{lv}_s{s}", levels[lv], 900 + s)
    for s in range(3):  # peak: 15 min at 2.2 s, 30 min at 1.45 s, 15 min at 2.2 s
        a = trips(f"tmp_a{s}", 2.2, 950 + s, 900, 0)
        b = trips(f"tmp_b{s}", 1.45, 960 + s, 2700, 900)
        c = trips(f"tmp_c{s}", 2.2, 970 + s, 3600, 2700)
        merge(f"test_peak_s{s}", [a, b, c])
    for f in os.listdir(OUT):
        if f.startswith("tmp_") or f.endswith(".trips.xml") or f.endswith(".alt.xml"):
            os.remove(os.path.join(OUT, f))
    print(sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
