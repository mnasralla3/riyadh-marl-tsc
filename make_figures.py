"""Rebuild results/eval_combined(_rev).csv, results/table_summary(_rev).csv and the paper figures (map, clean comparison, robustness, communication, training curves).

usage: python make_figures.py            (reads results/*.jsonl and net/corridor_v2.net.xml)
Figure 2 is a hand-drawn schematic (make_fig2_schematic in this file).
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, "results"), os.path.join(HERE, "figures_reproduced")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "axes.titlelocation": "left", "legend.frameon": False})
NAMES = {"fixed": "Imported programmes", "fixed_opt": "Fixed-time (Webster, coordinated)", "maxpressure": "Max-Pressure",
         "actuated": "Actuated (SUMO)", "actuated_1s": "Actuated (shared detectors)", "ippo": "Independent PPO",
         "ippo_rand": "Independent PPO + randomisation", "fullcomm": "Always-communicate", "proposed": "Proposed"}
COL = {"fixed": "#bdbdbd", "fixed_opt": "#616161", "maxpressure": "#7b5ea7", "actuated": "#4c8c4a",
       "actuated_1s": "#9cc58f", "ippo": "#c9893b", "ippo_rand": "#8a5a00", "fullcomm": "#5aa0c8", "proposed": "#c0392b"}


def load(path):
    rows = []
    for l in open(path):
        d = json.loads(l); c = d["controller"]
        m = c.rsplit("_s", 1)[0] if "_s" in c and c[-1].isdigit() else c
        rows.append(dict(ctrl=c, method=m, scen=d["scenario"], level=d["scenario"].split("_")[1], stress=d["stress"], **d["res"]))
    return pd.DataFrame(rows)


def combined():
    e1, e2 = load(f"{RES}/eval.jsonl"), load(f"{RES}/eval2.jsonl")
    # round 2 re-evaluated every learned-gate policy with sampled broadcasts; keep round 1 for the rest
    keep1 = e1[e1.method.isin(["fixed", "actuated", "maxpressure", "ippo", "fullcomm"])]
    e3 = load(f"{RES}/eval_act_tuned.jsonl")
    E = pd.concat([keep1, e2[e2.method != "actuated_det"], e3], ignore_index=True)
    E.to_csv(f"{RES}/eval_combined.csv", index=False)
    return E


def combined_rev(E):
    """Add the revision runs (results/eval_rev.jsonl): optimised fixed-time, 1 s actuated control on the shared
    detectors, independent PPO with randomisation, undetected (stuck-at) faults, message removal, and the teleport
    and 99th-percentile metrics of the re-run Table 2 controllers (whose other metrics match the original runs)."""
    rows = []
    for l in open(f"{RES}/eval_rev.jsonl"):
        d = json.loads(l); c = d["controller"]
        m = c.rsplit("_s", 1)[0] if "_s" in c and c[-1].isdigit() else c
        rows.append(dict(group=d["group"], ctrl=c, method=m, scen=d["scenario"], level=d["scenario"].split("_")[1],
                         stress=d["stress"], **d["res"]))
    R = pd.DataFrame(rows)
    extra = R[R.group == "rerun"][["ctrl", "scen", "p99_delay", "teleports"]]
    E = E.merge(extra.assign(stress="clean"), on=["ctrl", "scen", "stress"], how="left")
    new = R[R.group.isin(["fixed_opt", "act1s", "stuck", "nomsg", "ippo_rand"])].drop(columns=["group"])
    E = pd.concat([E, new], ignore_index=True)
    E.to_csv(f"{RES}/eval_combined_rev.csv", index=False)
    return E


def summary_rev(E):
    C = E[E.stress == "clean"]; rows = []
    for m in ["fixed", "fixed_opt", "maxpressure", "actuated", "actuated_1s", "ippo", "ippo_rand", "fullcomm", "proposed",
              "abl_lam0", "abl_lam05", "abl_nofair", "abl_norand", "main"]:
        d = C[C.method == m]
        if d.empty:
            continue
        per = lambda col: d.groupby("ctrl")[col].mean()
        s = E[(E.method == m) & E.level.isin(["L3", "peak"])].groupby(["ctrl", "stress"]).mean_delay.mean().unstack()
        dd = lambda k: (s[k] - s["clean"]).mean() if k in s and "clean" in s else np.nan
        rows.append(dict(method=m, mean_delay=per("mean_delay").mean(),
                         seed_sd=per("mean_delay").std(ddof=1) if d.ctrl.nunique() > 1 else np.nan,
                         p95=per("p95_delay").mean(), p99=per("p99_delay").mean() if "p99_delay" in d else np.nan,
                         max_wait=per("max_wait").mean(), gini=per("gini_delay").mean(), unfinished=per("unfinished").mean(),
                         teleports=per("teleports").mean() if "teleports" in d else np.nan,
                         msgs_min=per("msgs_per_agent_min").mean(), d_fault30=dd("fault30"), d_stuck30=dd("stuck30"),
                         d_combined=dd("combined"), d_nomsg=dd("nomsg")))
    T = pd.DataFrame(rows).set_index("method"); T.round(3).to_csv(f"{RES}/table_summary_rev.csv"); return T


def summary(E):
    C = E[E.stress == "clean"]; rows = []
    for m in ["fixed", "maxpressure", "actuated", "actuated_tuned", "ippo", "fullcomm", "proposed",
              "abl_lam0", "abl_lam05", "abl_nofair", "abl_norand", "main"]:
        d = C[C.method == m]
        per = lambda col: d.groupby("ctrl")[col].mean()
        s = E[(E.method == m) & E.level.isin(["L3", "peak"])].groupby(["ctrl", "stress"]).mean_delay.mean().unstack()
        rows.append(dict(method=m, mean_delay=per("mean_delay").mean(), seed_sd=per("mean_delay").std(ddof=1) if d.ctrl.nunique() > 1 else np.nan,
                         p95=per("p95_delay").mean(), max_wait=per("max_wait").mean(), gini=per("gini_delay").mean(),
                         unfinished=per("unfinished").mean(), msgs_min=per("msgs_per_agent_min").mean(),
                         d_fault30=(s["fault30"] - s["clean"]).mean() if "fault30" in s else np.nan,
                         d_combined=(s["combined"] - s["clean"]).mean() if "combined" in s else np.nan))
    T = pd.DataFrame(rows).set_index("method"); T.round(3).to_csv(f"{RES}/table_summary.csv"); return T


def fig3(E):
    C = E[E.stress == "clean"]; meths = [m for m in NAMES if (C.method == m).any()]; levels = ["L1", "L3", "L5", "peak"]
    nm = len(meths); w = 0.8 / nm
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.9, 1, 1], wspace=0.45))
    ax = axs[0]
    for k, m in enumerate(meths):
        for i, lv in enumerate(levels):
            per = C[(C.method == m) & (C.level == lv)].groupby("ctrl").mean_delay.mean().values; x = i + (k - (nm - 1) / 2) * w
            ax.scatter(np.full(len(per), x), per, s=7, color=COL[m], alpha=0.45, lw=0)
            ax.plot([x - w * 0.4, x + w * 0.4], [per.mean()] * 2, color=COL[m], lw=2.0)
    ax.set_yscale("log"); ax.yaxis.set_major_locator(FixedLocator([40, 60, 100, 200, 300])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["40", "60", "100", "200", "300"]); ax.set_xticks(range(4)); ax.set_xticklabels(["Low", "Medium", "High", "Peak"])
    ax.set_ylabel("Mean delay per vehicle (s)"); ax.set_title("Delay by demand level")
    for j, (col, lab, tk) in enumerate([("p95_delay", "95th-percentile delay (s)", [100, 200, 500, 1000]),
                                        ("max_wait", "Worst wait of a vehicle (s)", [200, 500, 1000, 2000])]):
        ax = axs[j + 1]
        for k, m in enumerate(meths):
            per = C[C.method == m].groupby("ctrl")[col].mean().values
            ax.scatter(np.full(len(per), k), per, s=9, color=COL[m], alpha=0.5, lw=0)
            ax.plot([k - 0.35, k + 0.35], [per.mean()] * 2, color=COL[m], lw=2.0)
        ax.set_yscale("log"); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_locator(FixedLocator(tk))
        ax.set_yticklabels([str(t) if t < 1000 else f"{t // 1000}k" for t in tk]); ax.set_xticks([])
        ax.set_ylabel(lab); ax.set_title("Tail delay" if j == 0 else "Worst-case wait")
    fig.legend([plt.Line2D([], [], color=COL[m], lw=2.4) for m in meths], [NAMES[m] for m in meths], loc="lower center", ncol=3)
    fig.subplots_adjust(bottom=0.33); fig.savefig(f"{OUT}/Fig3_clean_comparison.png"); plt.close(fig)


def fig4(E):
    S = E[E.level.isin(["L3", "peak"])]; fm = ["maxpressure", "actuated_1s", "ippo", "ippo_rand", "fullcomm", "proposed"]
    xs, st = [0, 10, 20, 30], ["clean", "fault10", "fault20", "fault30"]
    conds = ["fault30", "stuck30", "noise20", "delay3", "delay6", "loss30", "loss50", "nomsg", "combined"]
    lab = ["30 %\nfailed", "30 %\nstuck", "noise\n0.2", "15 s\nlag", "30 s\nlag", "30 %\nloss", "50 %\nloss", "no\nmsgs", "all"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1.6], wspace=0.3))
    ax = axs[0]
    for m in fm:
        g = S[S.method == m].groupby(["ctrl", "stress"]).mean_delay.mean().unstack()
        use = [(x, c) for x, c in zip(xs, st) if c in g]
        if len(use) < 2:
            continue
        xs_m = [x for x, _ in use]; g = g[[c for _, c in use]]
        if len(g) > 1:
            ax.fill_between(xs_m, g.min().values, g.max().values, color=COL[m], alpha=0.15, lw=0)
        ax.plot(xs_m, g.mean().values, "-o" if len(xs_m) > 2 else "--o", color=COL[m], ms=3.5, lw=1.6)
    ax.set_yscale("log"); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_locator(FixedLocator([40, 60, 100, 150, 250]))
    ax.set_yticklabels(["40", "60", "100", "150", "250"]); ax.set_xticks(xs)
    ax.set_xlabel("Detectors failed (%)"); ax.set_ylabel("Mean delay per vehicle (s)"); ax.set_title("Detector failure")
    ax = axs[1]
    bm = ["ippo", "ippo_rand", "fullcomm", "proposed"]
    for k, m in enumerate(bm):
        g = S[S.method == m].groupby(["ctrl", "stress"]).mean_delay.mean().unstack()
        d = g[[c for c in conds if c in g]].sub(g["clean"], axis=0)
        for i, c in enumerate(conds):
            if c not in d:
                continue
            x = i + (k - 1.5) * 0.2
            ax.scatter(np.full(len(d), x), d[c].values, s=8, color=COL[m], alpha=0.5, lw=0)
            ax.plot([x - 0.08, x + 0.08], [d[c].mean()] * 2, color=COL[m], lw=2.0)
    ax.axhline(0, color="#777777", lw=0.7); ax.set_xticks(range(len(conds))); ax.set_xticklabels(lab)
    ax.set_ylabel("Change in mean delay (s)"); ax.set_title("Change from intact sensing and channel")
    fig.legend([plt.Line2D([], [], color=COL[m], lw=2.4) for m in fm], [NAMES[m] for m in fm], loc="lower center", ncol=3)
    fig.subplots_adjust(bottom=0.34); fig.savefig(f"{OUT}/Fig4_robustness.png"); plt.close(fig)


def fig5(E):
    V = {"fullcomm": ("Always-communicate", "#5aa0c8"), "abl_lam0": ("Learned gate, λ = 0", "#e39b8f"),
         "proposed": ("Proposed, λ = 0.01", "#c0392b"), "abl_lam05": ("Learned gate, λ = 0.05", "#7a1d14")}
    C = E[E.stress == "clean"]; floor = 0.002
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw=dict(wspace=0.42)); ax = axs[0]
    for m, (nm, cl) in V.items():
        g = C[C.method == m].groupby("ctrl")[["msgs_per_agent_min", "mean_delay"]].mean()
        ax.scatter(np.maximum(g.msgs_per_agent_min, floor), g.mean_delay, s=16, color=cl, alpha=0.55, lw=0)
        ax.scatter([max(g.msgs_per_agent_min.mean(), floor)], [g.mean_delay.mean()], s=60, color=cl, marker="D", edgecolor="white", label=nm)
    g = C[C.method == "ippo"].groupby("ctrl").mean_delay.mean()
    ax.scatter(np.full(len(g), floor * 0.6), g, s=16, color=COL["ippo"], alpha=0.55, lw=0)
    ax.scatter([floor * 0.6], [g.mean()], s=60, color=COL["ippo"], marker="D", edgecolor="white", label="Independent PPO (none sent)")
    ax.set_xscale("log"); ax.set_xlim(floor * 0.35, 40); ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    ax.set_xticklabels(["0.01", "0.1", "1", "10"]); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Messages per agent per minute"); ax.set_ylabel("Mean delay (s)"); ax.set_title("Messages sent vs delay")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7)
    ax = axs[1]
    for k, m in enumerate(["abl_lam0", "proposed", "abl_lam05"]):
        g = E[E.method == m].groupby("ctrl")[["gate_corr", "send_rate"]].mean()
        ax.scatter(np.full(len(g), k), g.gate_corr, s=16, color=V[m][1], alpha=0.6, lw=0)
        ax.plot([k - 0.25, k + 0.25], [g.gate_corr.mean()] * 2, color=V[m][1], lw=2.4)
        ax.text(k, -0.13, f"sends {100 * g.send_rate.mean():.1f} %\nof decisions", ha="center", va="top", fontsize=7)
    ax.axhline(0, color="#777777", lw=0.7); ax.set_xticks(range(3)); ax.set_xticklabels(["λ = 0", "λ = 0.01\n(proposed)", "λ = 0.05"])
    ax.set_ylim(-0.34, 0.82); ax.set_ylabel("Send probability vs\nlocal change (corr.)"); ax.set_title("Is the gate event-triggered?")
    fig.subplots_adjust(bottom=0.34); fig.savefig(f"{OUT}/Fig5_communication.png"); plt.close(fig)


ROAD_NAMES = {  # OpenStreetMap name of the carriageway -> label on the map
    "Imam Saud Rd": ("الإمام سعود بن عبدالعزيز بن محمد", "طريق الإمام سعود بن عبد العزيز بن محمد"),
    "Olaya St": ("شارع العليا",),
    "King Fahd Rd": ("طريق الملك فهد",),
    "Takhassusi Rd": ("طريق التخصصي",),
    "King Abdullah Rd": ("الملك عبدالله", "طريق الملك عبدالله"),
}


def _place_label(ax, pts, avoid, taken, text, offset=55.0):
    """Put a road name beside the road, parallel to it, at the candidate position farthest from markers."""
    pts = np.asarray(pts); c = pts.mean(0)
    u = np.linalg.svd(pts - c)[2][0]
    if u[0] < 0:
        u = -u
    ang = np.degrees(np.arctan2(u[1], u[0]))
    nrm = np.array([-u[1], u[0]])
    proj = (pts - c) @ u
    best = None
    for q in np.linspace(0.12, 0.88, 39):
        t = np.quantile(proj, q)
        base = pts[np.argmin(np.abs(proj - t))]
        for side, off in [(sd, o) for sd in (1, -1) for o in (offset, offset + 45, offset + 90)]:
            p = base + side * off * nrm
            half = 29.0 * len(text) + 40                     # half length of the label at 8.5 pt on this map (m)
            span = [p + k * half * u for k in np.linspace(-1, 1, 9)]
            d = min(np.linalg.norm(np.asarray(avoid) - s_, axis=1).min() for s_ in span)
            if taken:                                        # keep whole labels apart, not only their centres
                d = min([d] + [np.linalg.norm(np.asarray(taken) - s_, axis=1).min() - 60 for s_ in span])
            score = min(d, 260) - 30 * abs(q - 0.5) - 0.4 * (off - offset)
            if best is None or score > best[0]:
                best = (score, p, d, span)
    ax.text(*best[1], text, rotation=ang, rotation_mode="anchor", ha="center", va="center", fontsize=8.5,
            color="#222222", zorder=8, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    taken.extend(best[3])
    return best[2]


def fig1():
    import sumolib
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    net = sumolib.net.readNet(os.path.join(HERE, "net", "corridor_v2.net.xml"), withPrograms=True)
    edges = [e for e in net.getEdges() if e.getFunction() != "internal"]
    segs = [e.getShape() for e in edges]; widths = [0.25 + 0.35 * e.getLaneNumber() for e in edges]
    P = {t.getID(): np.mean([c[0].getEdge().getToNode().getCoord() for c in t.getConnections()], 0) for t in net.getTrafficLights()}
    ids = sorted(P); XY = np.array([P[i] for i in ids])
    near = {i: min(np.linalg.norm(P[i] - P[j]) for j in ids if j != i) for i in ids}
    groups = []
    for i in ids:
        hit = [g for g in groups if any(np.linalg.norm(P[i] - P[j]) < 150 for j in g)]
        new = [i] + [x for g in hit for x in g]; groups = [g for g in groups if g not in hit] + [new]
    allp = np.array([xy for sg in segs for xy in sg]); b = (*allp.min(0), *allp.max(0))   # extent of the roads
    IW = 1500; XR = b[2] + 120 + IW + 260                     # blank strip right of the roads for the inset
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * (b[3] - b[1] + 120) / (XR - b[0] + 60)))
    ax.add_collection(LineCollection(segs, linewidths=widths, colors="#a3a3a3", capstyle="round", zorder=1))
    centres = []
    for g in groups:
        c = np.mean([P[i] for i in g], 0); centres.append(c)
        ax.scatter(*c, s=60 + 30 * (len(g) - 1), c="#1f4e9c", edgecolor="white", linewidths=1, zorder=6)
        ax.text(c[0], c[1], str(len(g)), color="white", fontsize=7.5, ha="center", va="center", zorder=7, fontweight="bold")
    ax.set_xlim(b[0] - 60, XR); ax.set_ylim(b[1] - 60, b[3] + 60); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Olaya corridor, Riyadh: {len(P)} signals (one agent each) at {len(groups)} intersection areas", fontsize=10)
    # road names, kept clear of every marker
    avoid, taken = [np.asarray(c) for c in centres], []
    for label, names in ROAD_NAMES.items():
        pts = [xy for e in edges if e.getName() in names for xy in e.getShape()]
        if len(pts) > 4:
            _place_label(ax, pts, avoid, taken, label)
    # north arrow and scale bar
    x0, y0 = b[0] + 40, b[1] + 40
    ax.annotate("", xy=(x0 + 60, b[3] + 10), xytext=(x0 + 60, b[3] - 330),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7", lw=1.6, color="black"))
    ax.text(x0 + 60, b[3] - 420, "N", ha="center", va="center", fontsize=9)
    ax.plot([x0, x0 + 500], [y0, y0], color="black", lw=3, solid_capstyle="butt", zorder=8)
    ax.text(x0 + 250, y0 + 50, "500 m", ha="center", va="bottom", fontsize=8.5)
    # inset: the intersection area with most signals
    gbig = max(groups, key=len); cb = np.mean([P[i] for i in gbig], 0); r = 170
    ins = ax.inset_axes([b[2] + 220, b[1] - 20, IW, IW], transform=ax.transData)
    ins.add_collection(LineCollection(segs, linewidths=[w * 0.8 for w in widths], colors="#a3a3a3", capstyle="round"))
    close = [i for i in ids if near[i] < 25]; far = [i for i in ids if near[i] >= 25]
    ins.scatter(*np.array([P[i] for i in far]).T, s=28, c="#1f4e9c", edgecolor="white", linewidths=0.6, zorder=5)
    ins.scatter(*np.array([P[i] for i in close]).T, s=34, c="#e08a00", marker="s", edgecolor="white", linewidths=0.6, zorder=6)
    ins.set_xlim(cb[0] - r, cb[0] + r); ins.set_ylim(cb[1] - r, cb[1] + r); ins.set_aspect("equal")
    ins.set_xticks([]); ins.set_yticks([])
    ins.plot([cb[0] - r + 25, cb[0] - r + 125], [cb[1] - r + 28] * 2, color="black", lw=2.5, solid_capstyle="butt")
    ins.text(cb[0] - r + 75, cb[1] - r + 40, "100 m", ha="center", va="bottom", fontsize=8)
    ax.legend([Line2D([], [], ls="", marker="o", color="#1f4e9c", ms=6),
               Line2D([], [], ls="", marker="s", color="#e08a00", ms=6)],
              ["signal", "< 25 m to next signal"], loc="lower right", bbox_to_anchor=(XR - 40, b[1] + IW + 20),
              bbox_transform=ax.transData, frameon=False, fontsize=8, handletextpad=0.3)
    ax.indicate_inset((cb[0] - 60, cb[1] - 60, 120, 120), ins, edgecolor="#555555", alpha=0.8, lw=0.9)
    for a in (ax, ins):
        for sp in a.spines.values():
            sp.set_visible(True)
    fig.savefig(f"{OUT}/Fig1_study_area.png"); plt.close(fig)


def fig_training():
    """Training curves (Fig. 7): mean queue and longest unserved wait per decision, and broadcast rate,
    as a rolling mean over 25 episodes; line = mean of three seeds, band = range across seeds."""
    runs = {"proposed": "Proposed", "fullcomm": "Always-communicate", "ippo": "Independent PPO",
            "ippo_rand": "Independent PPO + randomisation", "abl_lam0": "Free broadcast (λ = 0)"}
    col = dict(COL, ippo_rand="#8a5a00", abl_lam0="#e07b39")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for m, lab in runs.items():
        logs = []
        for s in range(3):
            for base in (os.path.join(HERE, "models"), os.path.join(HERE, "runs_rev")):
                f = os.path.join(base, f"{m}_s{s}", "train_log.csv")
                if os.path.exists(f):
                    logs.append(pd.read_csv(f).iloc[:300]); break
        if len(logs) < 3:
            continue
        for ax, colname in zip(axs, ("mean_queue", "mean_starve", "send_rate")):
            if colname == "send_rate" and m not in ("proposed", "abl_lam0"):
                continue
            Y = np.array([l[colname].rolling(25, min_periods=5).mean().values for l in logs])
            x = np.arange(Y.shape[1]) + 1
            ax.fill_between(x, Y.min(0), Y.max(0), color=col[m], alpha=0.18, lw=0)
            ax.plot(x, Y.mean(0), color=col[m], lw=1.4, label=lab)
    axs[0].set_ylabel("Halting vehicles per signal"); axs[0].set_title("Queue")
    axs[1].set_ylabel("Longest unserved wait (s)"); axs[1].set_title("Starvation")
    axs[2].set_ylabel("Share of decisions with a broadcast"); axs[2].set_title("Broadcast rate")
    for ax in axs:
        ax.set_xlabel("Training episode"); ax.set_xlim(1, 300)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(f"{OUT}/Fig7_training.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    E = combined(); summary(E)
    if os.path.exists(f"{RES}/eval_rev.jsonl"):
        E = combined_rev(E); print(summary_rev(E).round(1))
    fig3(E); fig4(E); fig5(E); fig_training()
    try:
        fig1()
    except ImportError:
        print("sumolib not installed: Figure 1 skipped")
