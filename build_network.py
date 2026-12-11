"""Build the Olaya corridor scenario from the Riyadh base network.

1. Cut a 3 x 3 km window around Olaya / King Fahd Rd from riyadh_osmsignals.net.xml.gz
   (base network from github.com/mnasralla3/riyadh-ed-ambulance-sim, OpenStreetMap, ODbL).
2. Split two signal groups that the OSM import had merged across three junctions each
   (their programmes served one movement at a time) into one signal per junction.
3. Rebuild all signal programmes with SUMO defaults: static 90 s cycle, 3 s yellow
   (fixed-time baseline), and an actuated copy (gap-based actuation baseline).

usage: python build_network.py path/to/riyadh_osmsignals.net.xml.gz
"""
import os, re, sys, subprocess
import sumo

B = os.path.join(sumo.SUMO_HOME, "bin", "netconvert")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "net")
BOX = "12054,17188,15054,20188"            # network x/y metres; centre about 46.656 E, 24.734 N
SPLIT = ("12078257849", "5191440964")       # prefixes of the merged signal groups


def nc(*args):
    subprocess.run([B, *args, "--no-warnings"], check=True, capture_output=True)


def main(base):
    os.makedirs(os.path.join(OUT, "plain"), exist_ok=True)
    cut = os.path.join(OUT, "corridor.net.xml")
    nc("-s", base, "--keep-edges.in-boundary", BOX, "--keep-edges.components", "1", "-o", cut)
    nc("-s", cut, "--plain-output-prefix", os.path.join(OUT, "plain", "c"))
    pat = "|".join(SPLIT)
    nod = os.path.join(OUT, "plain", "c.nod.xml")
    s = open(nod).read()
    s = re.sub(r'<node [^>]*tl="joinedS_(?:%s)[^"]*"[^>]*>' % pat,
               lambda m: re.sub(r' tl="[^"]*"', ' tl="%s"' % re.search(r' id="([^"]+)"', m.group(0)).group(1), m.group(0)), s)
    open(nod, "w").write(s)
    tll = os.path.join(OUT, "plain", "c.tll.xml")
    t = open(tll).read()
    t = re.sub(r'\s*<tlLogic id="joinedS_(?:%s).*?</tlLogic>' % pat, "", t, flags=re.S)
    t = re.sub(r'\s*<connection [^>]*tl="joinedS_(?:%s)[^"]*"[^>]*/>' % pat, "", t)
    open(tll, "w").write(t)
    p = lambda e: os.path.join(OUT, "plain", "c." + e)
    common = ["--tls.rebuild", "true", "--tls.cycle.time", "90", "--tls.yellow.time", "3"]
    v2 = os.path.join(OUT, "corridor_v2.net.xml")
    nc("--node-files", p("nod.xml"), "--edge-files", p("edg.xml"), "--connection-files", p("con.xml"),
       "--tllogic-files", p("tll.xml"), "--type-files", p("typ.xml"), "--tls.default-type", "static", *common, "-o", v2)
    nc("-s", v2, "--tls.default-type", "actuated", *common, "-o", v2.replace(".net.xml", "_act.net.xml"))
    print("built", v2)


if __name__ == "__main__":
    main(sys.argv[1])
