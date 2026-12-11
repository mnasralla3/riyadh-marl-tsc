"""Render the reader-facing animation of the Olaya corridor experiment.

Inputs (from the recording cell): rec_<ctrl>.json, fcd_<ctrl>.xml, tripinfo_<ctrl>.xml
for ctrl in {fixed, proposed}. Output: an H.264 MP4 at 1920x1080.
"""
import json, subprocess, xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import sumolib

W, H_PX, DPI, FPS = 1920, 1080, 100, 24
C_ROAD, C_ROAD_MAIN = "#d4d4d4", "#b5b5b5"
C_MOVE, C_STOP = "#3f6fb0", "#e07b00"
C_G, C_Y, C_R = "#1a9850", "#f2b400", "#d7301f"
C_MSG, C_AGENT, C_TXT, C_META = "#008b8b", "#008b8b", "#222222", "#666666"
FONT = "DejaVu Sans"


def load_fcd(path):
    out = {}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "timestep":
            t = int(round(float(el.get("time"))))
            v = [(float(c.get("x")), float(c.get("y")), float(c.get("speed"))) for c in el.findall("vehicle")]
            out[t] = np.array(v, float).reshape(-1, 3)
            el.clear()
    return out


def trip_stats(path):
    tl = np.array([float(t.get("timeLoss")) for t in ET.parse(path).getroot().iter("tripinfo")])
    return dict(n=len(tl), mean=tl.mean(), p95=np.percentile(tl, 95), worst=tl.max())


def road_segments(net):
    segs, main = [], []
    for e in net.getEdges():
        if e.getFunction() == "internal":
            continue
        major = e.getLaneNumber() >= 3
        for ln in e.getLanes():
            sh = ln.getShape()
            for a, b in zip(sh[:-1], sh[1:]):
                (main if major else segs).append([a, b])
    return segs, main


def signal_heads(net, meta):
    """For each agent: list of (x, y, link indices) at the stop line of each incoming lane."""
    heads = {}
    for tid, link_in in meta["links"].items():
        lanes = {}
        for j, l in enumerate(link_in):
            if l:
                lanes.setdefault(l, []).append(j)
        hs = []
        for l, idx in lanes.items():
            sh = net.getLane(l).getShape()
            (x0, y0), (x1, y1) = sh[-2], sh[-1]
            d = np.hypot(x1 - x0, y1 - y0) or 1.0
            hs.append((x1 - 4 * (x1 - x0) / d, y1 - 4 * (y1 - y0) / d, idx))
        heads[tid] = hs
    return heads


def head_colours(heads, states):
    xy, col = [], []
    for tid, hs in heads.items():
        s = states.get(tid, "")
        for x, y, idx in hs:
            c = [s[j] for j in idx if j < len(s)]
            xy.append((x, y))
            col.append(C_G if any(ch in "Gg" for ch in c) else C_Y if any(ch in "yY" for ch in c) else C_R)
    return np.array(xy), col


def hms(t):
    return f"{int(t)//3600:02d}:{int(t)%3600//60:02d}:{int(t)%60:02d}"


def intro(ffmpeg, segs, main, pos, meta, cx, cy, span):
    """About 9 s: the network, its agents and neighbour graph, then the per-agent model."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig = plt.figure(figsize=(W / DPI, H_PX / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.02, 0.10, 0.50, 0.78])
    ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal"); ax.axis("off")
    rl = LineCollection(segs, colors=C_ROAD, linewidths=0.8); ax.add_collection(rl)
    rm = LineCollection(main, colors=C_ROAD_MAIN, linewidths=1.0); ax.add_collection(rm)
    fig.text(0.02, 0.95, "Multi-agent RL traffic-signal control on the Olaya corridor, Riyadh",
             fontsize=26, fontweight="bold", color=C_TXT, va="center")
    cap = fig.text(0.02, 0.06, "", fontsize=19, color=C_TXT, va="center")
    ids = sorted(pos); P = np.array([pos[i] for i in ids])
    ag = ax.scatter([], [], s=150, color=C_AGENT, edgecolors="white", linewidths=1.5, zorder=4)
    edges = []
    for a in ids:
        for b in meta["neigh"][a]:
            if (b, a) not in edges:
                edges.append((a, b))
    el = LineCollection([], colors=C_MSG, linewidths=1.6, alpha=0.6, zorder=3); ax.add_collection(el)
    axm = fig.add_axes([0.55, 0.10, 0.43, 0.78]); axm.axis("off"); axm.set_xlim(0, 1); axm.set_ylim(0, 1)
    axm.text(0, 0.98, "What each agent does every 5 s", fontsize=21, fontweight="bold", color=C_TXT, va="top")
    boxes = [  # (x, y, w, h, text, colour, stage)
        (0.00, 0.74, 0.44, 0.13, "Local detectors\nqueue · count · wait · health\n(some may fail)", "#eeeeee", 1),
        (0.52, 0.74, 0.47, 0.13, "Messages from ≤ 4 neighbours\nwith their age\n(may arrive late or be lost)", "#e0f2f1", 1),
        (0.00, 0.50, 0.44, 0.13, "Phase encoder\nwith time since each\nphase was last served", "#eeeeee", 2),
        (0.52, 0.50, 0.47, 0.13, "Attention over\nneighbour messages", "#e0f2f1", 2),
        (0.00, 0.22, 0.44, 0.15, "Actor\nnext green phase", "#fff3d6", 3),
        (0.52, 0.22, 0.47, 0.15, "Send gate\nsend a message now? (yes/no)", "#e0f2f1", 3),
    ]
    arrows = [((0.22, 0.74), (0.22, 0.63), 2), ((0.755, 0.74), (0.755, 0.63), 2),
              ((0.22, 0.50), (0.22, 0.37), 3), ((0.755, 0.50), (0.755, 0.37), 3),
              ((0.52, 0.565), (0.45, 0.565), 2), ((0.22, 0.50), (0.70, 0.37), 3)]
    art = []
    for x, y, w, h, t, c, stg in boxes:
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=c, ec="#888888", lw=1.2)
        tx = axm.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=15, color=C_TXT, linespacing=1.35)
        axm.add_patch(b); art.append((stg, [b, tx]))
    for (p0, p1, stg) in arrows:
        a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=18, color="#666666", lw=1.6)
        axm.add_patch(a); art.append((stg, [a]))
    rw = axm.text(0, 0.10, "Reward: shorter queues, no phase starved for long,\nfew messages, help to neighbours",
                  fontsize=15, color=C_TXT, va="top", linespacing=1.4)
    tr = axm.text(0, 0.00, "Trained in simulation with one shared policy (PPO, centralised critic)\n"
                  "under random detector failures and V2X delay and loss.", fontsize=14, color=C_META, va="top",
                  linespacing=1.4)
    art.append((4, [rw, tr]))
    def show(stage):
        for stg, objs in art:
            for o in objs:
                o.set_visible(stg <= stage)
    def emit(n=1):
        fig.canvas.draw(); buf = bytes(fig.canvas.buffer_rgba())
        for _ in range(n):
            ffmpeg.stdin.write(buf)
    show(0)
    N1, N2, N3 = 30, 36, 30
    for f in range(N1):                           # roads fade in
        a = (f + 1) / N1; rl.set_alpha(a); rm.set_alpha(a)
        cap.set_text("The Olaya corridor network in SUMO, built from OpenStreetMap"); emit()
    emit(18)
    order = np.argsort(-P[:, 1])                  # junctions appear north to south
    for f in range(N2):
        n = int(np.ceil((f + 1) / N2 * len(ids)))
        ag.set_offsets(P[order[:n]])
        cap.set_text(f"Each of the {len(ids)} signal controllers is a learning agent"); emit()
    emit(18)
    for f in range(N3):
        n = int(np.ceil((f + 1) / N3 * len(edges)))
        el.set_segments([[pos[a], pos[b]] for a, b in edges[:n]])
        cap.set_text("Agents can message their nearest neighbours over V2X"); emit()
    emit(18)
    for stage in (1, 2, 3, 4):
        show(stage)
        cap.set_text(["", "Inputs: local detectors and neighbours' messages",
                      "The policy encodes the phases and weighs the messages",
                      "Two outputs: the next phase, and whether to send a message",
                      "Same vehicles, same seed: next, the imported programmes vs. the learned controller"][stage])
        emit(40)
    emit(24)
    plt.close(fig)


def render(cache, net_path, out_mp4, horizon=3600, per=5):
    net = sumolib.net.readNet(net_path)
    rec = {c: json.load(open(f"{cache}/rec_{c}.json")) for c in ("fixed", "proposed")}
    fcd = {c: load_fcd(f"{cache}/fcd_{c}.xml") for c in ("fixed", "proposed")}
    st = {c: trip_stats(f"{cache}/tripinfo_{c}.xml") for c in ("fixed", "proposed")}
    meta = rec["proposed"]["meta"]
    pos = {k: np.array(v) for k, v in meta["pos"].items()}
    ids = sorted(pos)
    heads = signal_heads(net, meta)
    segs, main = road_segments(net)
    P = np.array(list(pos.values()))
    cx, cy = P.mean(0); span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1])) / 2 + 350
    times = list(range(0, horizon + 1, per))
    halt = {c: np.array([int((fcd[c].get(t, np.zeros((0, 3)))[:, 2] < 0.5).sum()) for t in times]) for c in rec}
    sends = rec["proposed"]["sends"]
    cum_msgs = np.cumsum([len(sends.get(str(t), [])) for t in times])
    n_ag = len(ids)
    always_per_step = n_ag                      # always-communicate sends every agent at every decision

    plt.rcParams.update({"font.family": FONT, "font.size": 15})
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                               "-s", f"{W}x{H_PX}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                               "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                               "-movflags", "+faststart", out_mp4], stdin=subprocess.PIPE)
    intro(ffmpeg, segs, main, pos, meta, cx, cy, span)
    fig = plt.figure(figsize=(W / DPI, H_PX / DPI), dpi=DPI, facecolor="white")
    # layout: title band, two square maps, right-hand narrow column of live counters, bottom chart
    axL = fig.add_axes([0.015, 0.235, 0.36, 0.64])
    axR = fig.add_axes([0.385, 0.235, 0.36, 0.64])
    axC = fig.add_axes([0.06, 0.06, 0.685, 0.13])
    axI = fig.add_axes([0.765, 0.06, 0.225, 0.815]); axI.axis("off")
    maps = {"fixed": axL, "proposed": axR}
    for c, ax in maps.items():
        ax.add_collection(LineCollection(segs, colors=C_ROAD, linewidths=0.8, zorder=1))
        ax.add_collection(LineCollection(main, colors=C_ROAD_MAIN, linewidths=1.0, zorder=1))
        ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span, cy + span)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#cccccc")
    axL.set_title("Imported programmes (90 s cycle)", loc="left", fontsize=19, color=C_TXT, pad=8)
    axR.set_title("Proposed MARL controller", loc="left", fontsize=19, color=C_MSG, pad=8, fontweight="bold")
    # scale bar on the left map
    x0, y0 = cx - span + 150, cy - span + 150
    axL.plot([x0, x0 + 1000], [y0, y0], color=C_TXT, lw=2.5, zorder=6)
    axL.text(x0 + 500, y0 + 70, "1 km", ha="center", va="bottom", fontsize=13, color=C_TXT, zorder=6)

    veh = {c: ax.scatter([], [], s=16, lw=0, zorder=3) for c, ax in maps.items()}
    sig = {c: ax.scatter([], [], s=30, marker="s", edgecolors="#333333", linewidths=0.5, zorder=4)
           for c, ax in maps.items()}
    msg_lc = LineCollection([], colors=C_MSG, linewidths=3.2, zorder=5); axR.add_collection(msg_lc)
    pulse = axR.scatter([], [], s=260, facecolors="none", edgecolors=C_MSG, linewidths=2.2, zorder=5)
    agents_L = axL.scatter(P[:, 0], P[:, 1], s=0, zorder=2)

    # bottom chart: vehicles queued at the signals, drawn as time advances
    tm = np.array(times) / 60.0
    axC.set_xlim(0, horizon / 60); ymax = max(h.max() for h in halt.values()) * 1.1
    axC.set_ylim(0, ymax)
    for s in ("top", "right"):
        axC.spines[s].set_visible(False)
    axC.set_xlabel("Simulated time (min)", fontsize=14)
    axC.set_ylabel("Vehicles\nstopped", fontsize=14)
    axC.tick_params(labelsize=13)
    lnF, = axC.plot([], [], color="#555555", lw=2.2)
    lnP, = axC.plot([], [], color=C_MSG, lw=2.6)
    tF = axC.text(0, 0, "Imported", color="#555555", fontsize=14, va="center")
    tP = axC.text(0, 0, "MARL", color=C_MSG, fontsize=14, va="center", fontweight="bold")
    cursor = axC.axvline(0, color="#999999", lw=1)

    title = fig.text(0.015, 0.955, "Multi-agent RL traffic-signal control on the Olaya corridor, Riyadh",
                     fontsize=24, fontweight="bold", color=C_TXT, va="center")
    sub = fig.text(0.015, 0.915, "SUMO microsimulation · peak-hour test demand (unseen in training) · "
                   "same vehicles, same seed in both panels", fontsize=15, color=C_META, va="center")
    clock = fig.text(0.985, 0.955, "", fontsize=24, color=C_TXT, va="center", ha="right", family="DejaVu Sans Mono")

    # right-hand column: legend and live counters
    y = 0.98
    def label(txt, dy, **kw):
        nonlocal y
        axI.text(0, y, txt, transform=axI.transAxes, va="top", **kw); y -= dy
    label("Legend", 0.05, fontsize=17, fontweight="bold", color=C_TXT)
    leg = [("o", C_MOVE, "Vehicle moving"), ("o", C_STOP, "Vehicle stopped (queued)"),
           ("s", C_G, "Signal head: green"), ("s", C_Y, "Signal head: yellow"),
           ("s", C_R, "Signal head: red")]
    for m, c, t in leg:
        axI.scatter([0.03], [y - 0.012], s=90 if m == "s" else 70, marker=m, color=c,
                    edgecolors="#333333" if m == "s" else "none", linewidths=0.5, transform=axI.transAxes, clip_on=False)
        label("      " + t, 0.04, fontsize=14, color=C_TXT)
    axI.plot([0.005, 0.06], [y - 0.012, y - 0.012], color=C_MSG, lw=2.4, transform=axI.transAxes, clip_on=False)
    label("      V2X message to a neighbour", 0.07, fontsize=14, color=C_TXT)
    label("Live, this run", 0.05, fontsize=17, fontweight="bold", color=C_TXT)
    label("Vehicles stopped now", 0.038, fontsize=14, color=C_META)
    qF = axI.text(0, y, "", transform=axI.transAxes, va="top", fontsize=20, color="#555555")
    qP = axI.text(0.5, y, "", transform=axI.transAxes, va="top", fontsize=20, color=C_MSG, fontweight="bold")
    y -= 0.075
    label("MARL messages sent", 0.038, fontsize=14, color=C_META)
    mP = axI.text(0, y, "", transform=axI.transAxes, va="top", fontsize=20, color=C_MSG, fontweight="bold")
    y -= 0.045
    mA = axI.text(0, y, "", transform=axI.transAxes, va="top", fontsize=14, color=C_META, linespacing=1.4)
    y -= 0.11
    axI.text(0, y, f"{n_ag} signal controllers, each run by\none agent; all agents share one policy.\n"
             "Each agent chooses its next green\nphase every 5 s and decides whether\n"
             "to message up to 4 neighbours.", transform=axI.transAxes, va="top",
             fontsize=14, color=C_TXT, linespacing=1.45)

    def emit(n=1):
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        for _ in range(n):
            ffmpeg.stdin.write(bytes(buf))

    recent = []                                   # (frame, sender) for fading message lines
    for k, t in enumerate(times):
        for c in maps:
            v = fcd[c].get(t, np.zeros((0, 3)))
            veh[c].set_offsets(v[:, :2] if len(v) else np.zeros((0, 2)))
            veh[c].set_color([C_STOP if s < 0.5 else C_MOVE for s in v[:, 2]] if len(v) else [])
            xy, col = head_colours(heads, rec[c]["tls"][str(t)])
            sig[c].set_offsets(xy); sig[c].set_facecolor(col)
        for s in sends.get(str(t), []):
            recent.append((k, s))
        recent = [(f, s) for f, s in recent if k - f < 6]
        lines, alphas, pts = [], [], []
        for f, s in recent:
            a = 1.0 - (k - f) / 6
            for r in meta["neigh"][s]:
                lines.append([pos[s], pos[r]]); alphas.append(a)
            if f == k:
                pts.append(pos[s])
        msg_lc.set_segments(lines)
        msg_lc.set_color([(0, 0.545, 0.545, a) for a in alphas])
        pulse.set_offsets(np.array(pts) if pts else np.zeros((0, 2)))
        lnF.set_data(tm[:k + 1], halt["fixed"][:k + 1]); lnP.set_data(tm[:k + 1], halt["proposed"][:k + 1])
        tF.set_position((tm[k] + 0.6, halt["fixed"][k])); tP.set_position((tm[k] + 0.6, halt["proposed"][k]))
        cursor.set_xdata([tm[k], tm[k]])
        clock.set_text(f"t = {hms(t)}")
        qF.set_text(f"{halt['fixed'][k]}"); qP.set_text(f"{halt['proposed'][k]}")
        mP.set_text(f"{cum_msgs[k]:,}")
        mA.set_text(f"always-communicate would\nhave sent {k * always_per_step:,}")
        emit()
    emit(FPS)                                     # hold the last frame for one second

    # end card
    fig.clf()
    fig.text(0.5, 0.86, "Result of this peak-hour run", ha="center", fontsize=30, fontweight="bold", color=C_TXT)
    rows = [("Mean delay per trip", "mean", "{:.0f} s"), ("95th-percentile delay", "p95", "{:.0f} s"),
            ("Worst delay", "worst", "{:.0f} s"), ("Trips completed by 10 min after the hour", "n", "{:,}")]
    fig.text(0.62, 0.73, "Imported programmes", ha="right", fontsize=22, color="#555555")
    fig.text(0.86, 0.73, "Proposed MARL", ha="right", fontsize=22, color=C_MSG, fontweight="bold")
    for i, (lab, key, fmt) in enumerate(rows):
        yy = 0.64 - i * 0.08
        fig.text(0.10, yy, lab, fontsize=22, color=C_TXT)
        fig.text(0.62, yy, fmt.format(st["fixed"][key]), ha="right", fontsize=22, color="#555555")
        fig.text(0.86, yy, fmt.format(st["proposed"][key]), ha="right", fontsize=22, color=C_MSG, fontweight="bold")
    yy = 0.64 - len(rows) * 0.08
    fig.text(0.10, yy, "V2X messages sent", fontsize=22, color=C_TXT)
    fig.text(0.62, yy, "–", ha="right", fontsize=22, color="#555555")
    fig.text(0.86, yy, f"{int(cum_msgs[-1]):,}", ha="right", fontsize=22, color=C_MSG, fontweight="bold")
    fig.text(0.5, 0.12, "Delay = SUMO time loss against free-flow travel, for all trips of the run, "
             "including vehicles that finished after the hour.\nOne simulated run (test seed 0). "
             "Averages over all 12 test scenarios and 3 training seeds are in the paper.",
             ha="center", fontsize=15, color=C_META, linespacing=1.5)
    emit(FPS * 6)
    ffmpeg.stdin.close(); ffmpeg.wait()
    plt.close(fig)
    return st, int(cum_msgs[-1])
