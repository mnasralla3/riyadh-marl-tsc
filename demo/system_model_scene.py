"""Illustrated system model of the Olaya MARL signal-control study, drawn as SVG.

draw(t) returns an SVG string of the scene at animation time t (seconds); t=None gives the still
figure. Everything is drawn from primitives here (no clip art), in an isometric projection.
"""
import math

W, H = 2400, 1350
S = 6.2                      # pixels per metre
OX, OY = 464, 463            # screen position of world origin (intersection 2 at 840, 680)
C30, S30 = math.cos(math.radians(30)), 0.5

# palette
GROUND, BLOCK, KERB = "#efe9dd", "#e4dccb", "#d2c8b3"
ROAD, ROAD_EDGE, MARK, MARK_Y = "#5d6168", "#4b4f55", "#f4f4f4", "#f2c230"
TEAL, TEAL_D, TEAL_L = "#00897b", "#00695c", "#b2dfdb"
RED, AMBER, GREEN, OFF = "#e53935", "#ffb300", "#43a047", "#2b2b2b"
INK, META = "#1f2328", "#5b6470"
CAR_COLS = ["#d84343", "#3b6fb6", "#f1f1f1", "#2f2f35", "#e0a526", "#8a9aa8", "#4c8c4a", "#b04a8a"]
FONT = "DejaVu Sans, Open Sans, sans-serif"

ROADW = 9.0                  # half-width of every road
XS = [0.0, 70.0, 140.0]      # cross streets (intersections) along Olaya
X0, X1 = -40.0, 180.0        # extent of Olaya St
Y0, Y1 = -44.0, 44.0         # extent of the cross streets


def P(x, y, z=0.0):
    return OX + (x - y) * C30 * S, OY + (x + y) * S30 * S - z * S


def pts(seq):
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in seq)


def poly(seq, fill, stroke="none", sw=0, op=1.0, extra=""):
    return (f'<polygon points="{pts(seq)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'fill-opacity="{op}" stroke-linejoin="round" {extra}/>')


def quad(x0, y0, x1, y1, z=0.0, **kw):
    return poly([P(x0, y0, z), P(x1, y0, z), P(x1, y1, z), P(x0, y1, z)], **kw)


def shade(hexc, f):
    h = hexc.lstrip("#"); r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    if f < 1:
        r, g, b = (int(c * f) for c in (r, g, b))
    else:
        r, g, b = (int(c + (255 - c) * (f - 1)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def box(x0, y0, z0, x1, y1, z1, col, stroke=None, windows=False):
    """Visible faces of an axis-aligned box: top, x=x1 face, y=y1 face."""
    st = stroke or shade(col, 0.6)
    out = [poly([P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)], shade(col, 0.78), st, 0.8),
           poly([P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1)], shade(col, 0.9), st, 0.8),
           poly([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)], shade(col, 1.12), st, 0.8)]
    if windows and z1 - z0 > 5:
        wc = "#9fc3d9"
        for zz in [z0 + 2.2 + 3.2 * k for k in range(int((z1 - z0 - 2.5) / 3.2))]:
            for yy in [y0 + 1.2 + 3.0 * k for k in range(int((y1 - y0 - 1.5) / 3.0))]:
                out.append(poly([P(x1, yy, zz), P(x1, yy + 1.8, zz), P(x1, yy + 1.8, zz + 1.6), P(x1, yy, zz + 1.6)],
                                shade(wc, 0.85)))
            for xx in [x0 + 1.2 + 3.0 * k for k in range(int((x1 - x0 - 1.5) / 3.0))]:
                out.append(poly([P(xx, y1, zz), P(xx + 1.8, y1, zz), P(xx + 1.8, y1, zz + 1.6), P(xx, y1, zz + 1.6)], wc))
    return "".join(out)


def text(x, y, s, size=22, col=INK, anchor="start", weight="normal", style="normal", extra="", halo=False):
    halo = 'paint-order="stroke" stroke="white" stroke-width="6" stroke-linejoin="round"' if halo else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{col}" '
            f'text-anchor="{anchor}" font-weight="{weight}" font-style="{style}" {halo} {extra}>{s}</text>')


# ---------------------------------------------------------------- traffic model
class Lane:
    def __init__(self, ox, oy, dx, dy, length, stops, rate, phase_off):
        self.o, self.d, self.L, self.stops, self.rate = (ox, oy), (dx, dy), length, stops, rate
        self.cars, self.next_t, self.k = [], phase_off, 0

    def xy(self, s):
        return self.o[0] + self.d[0] * s, self.o[1] + self.d[1] * s


def lanes():
    out = []
    for yc, sgn in ((4.5, 1), (2.25 - 0.0, 1), (-2.25, -1), (-6.75, -1)):
        pass
    L = X1 - X0
    for k, yc in enumerate((6.75, 2.25)):             # Olaya, +x direction
        stops = [(xi - ROADW - 3.0 - X0, i, "EW") for i, xi in enumerate(XS)]
        out.append(Lane(X0, yc, 1, 0, L, stops, 1 / 4.2, 0.7 * k))
    for k, yc in enumerate((-2.25, -6.75)):           # Olaya, -x direction
        stops = [(X1 - (xi + ROADW + 3.0), i, "EW") for i, xi in reversed(list(enumerate(XS)))]
        out.append(Lane(X1, yc, -1, 0, L, stops, 1 / 4.6, 1.3 + 0.9 * k))
    Ly = Y1 - Y0
    for i, xi in enumerate(XS):
        out.append(Lane(xi - 4.5, Y0, 0, 1, Ly, [(-ROADW - 3.0 - Y0, i, "NS")], 1 / 7.5, 2.0 + i))
        out.append(Lane(xi + 4.5, Y1, 0, -1, Ly, [(Y1 - ROADW - 3.0, i, "NS")], 1 / 8.5, 3.1 + i))
    return out


def signal(i, t):
    """State of intersection i at time t: dict group -> 'G'|'Y'|'R'. Adaptive-looking, unequal greens."""
    plans = [(22, 12), (14, 20), (24, 10)]
    ew, ns = plans[i]; cyc = ew + 3 + ns + 3
    u = (t + [0, 9, 17][i]) % cyc
    if u < ew:
        return {"EW": "G", "NS": "R"}
    if u < ew + 3:
        return {"EW": "Y", "NS": "R"}
    if u < ew + 3 + ns:
        return {"EW": "R", "NS": "G"}
    return {"EW": "R", "NS": "Y"}


class Traffic:
    def __init__(self, t0=-150.0, dt=0.1):
        self.lanes, self.t, self.dt, self.uid = lanes(), t0, dt, 0

    def step(self):
        t, dt = self.t, self.dt
        for ln in self.lanes:
            if t >= ln.next_t:
                if not ln.cars or ln.cars[-1]["s"] > 9:
                    self.uid += 1
                    ln.cars.append(dict(s=0.0, v=9.0, col=CAR_COLS[(self.uid * 5) % len(CAR_COLS)], id=self.uid))
                ln.k += 1
                ln.next_t = t + (1 / ln.rate) * (0.55 + 0.9 * ((ln.k * 0.618) % 1))
            for j, c in enumerate(ln.cars):
                d = 1e9
                if j > 0:
                    d = ln.cars[j - 1]["s"] - c["s"] - 6.5
                for s_stop, i, g in ln.stops:
                    ahead = s_stop - c["s"]
                    if 0 <= ahead < 60:
                        st = signal(i, t)[g]
                        if st == "R" or (st == "Y" and ahead > 4):
                            d = min(d, ahead - 0.5)
                        break
                vt = max(0.0, min(12.0, d / 1.4))
                c["v"] = min(c["v"] + 2.8 * dt, vt) if vt > c["v"] else max(vt, c["v"] - 6 * dt)
                c["s"] += c["v"] * dt
            ln.cars = [c for c in ln.cars if c["s"] < ln.L]
        self.t += dt

    def run_to(self, t):
        while self.t < t - 1e-9:
            self.step()


# ---------------------------------------------------------------- static layers
def blocks():
    xs = [X0 - 12] + sum(([xi - ROADW, xi + ROADW] for xi in XS), []) + [X1 + 12]
    ys = [(Y0 - 12, -ROADW), (ROADW, Y1 + 12)]
    out = []
    for k in range(0, len(xs), 2):
        for y0, y1 in ys:
            out.append((xs[k], y0, xs[k + 1], y1))
    return out


def ground():
    o = [quad(X0 - 12, Y0 - 12, X1 + 12, Y1 + 12, fill=GROUND)]
    for x0, y0, x1, y1 in blocks():
        o.append(quad(x0, y0, x1, y1, fill=KERB))
        o.append(quad(x0 + 1.4, y0 + 1.4, x1 - 1.4, y1 - 1.4, fill=BLOCK))
    o.append(quad(X0 - 12, -ROADW, X1 + 12, ROADW, fill=ROAD))
    for xi in XS:
        o.append(quad(xi - ROADW, Y0 - 12, xi + ROADW, Y1 + 12, fill=ROAD))
    # markings
    def seg(a, b, col=MARK, w=1.6, dash=None):
        (x1, y1), (x2, y2) = P(*a), P(*b)
        d = f'stroke-dasharray="{dash}"' if dash else ""
        return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}" {d}/>'
    xa = [X0 - 12] + sum(([xi - ROADW - 3.4, xi + ROADW + 3.4] for xi in XS), []) + [X1 + 12]
    for k in range(0, len(xa), 2):
        a, b = xa[k], xa[k + 1]
        o.append(seg((a, -0.25), (b, -0.25), MARK_Y, 1.4)); o.append(seg((a, 0.25), (b, 0.25), MARK_Y, 1.4))
        for yy in (4.5, -4.5):
            o.append(seg((a, yy), (b, yy), MARK, 1.3, "9,9"))
    for i, xi in enumerate(XS):
        for ya, yb in ((Y0 - 12, -ROADW - 3.4), (ROADW + 3.4, Y1 + 12)):
            o.append(seg((xi, ya), (xi, yb), MARK_Y, 1.4))
        # stop lines
        o.append(seg((xi - ROADW - 3.4, 0.4), (xi - ROADW - 3.4, ROADW - 0.4), MARK, 2.6))
        o.append(seg((xi + ROADW + 3.4, -0.4), (xi + ROADW + 3.4, -ROADW + 0.4), MARK, 2.6))
        o.append(seg((xi - 0.4, -ROADW - 3.4), (xi - ROADW + 0.4, -ROADW - 3.4), MARK, 2.6))
        o.append(seg((xi + 0.4, ROADW + 3.4), (xi + ROADW - 0.4, ROADW + 3.4), MARK, 2.6))
        # zebra crossings
        for k in range(8):
            yy = -ROADW + 1.1 + k * 2.15
            o.append(quad(xi - ROADW - 2.9, yy, xi - ROADW - 0.6, yy + 1.0, fill=MARK))
            o.append(quad(xi + ROADW + 0.6, yy, xi + ROADW + 2.9, yy + 1.0, fill=MARK))
            xx = xi - ROADW + 1.1 + k * 2.15
            o.append(quad(xx, -ROADW - 2.9, xx + 1.0, -ROADW - 0.6, fill=MARK))
            o.append(quad(xx, ROADW + 0.6, xx + 1.0, ROADW + 2.9, fill=MARK))
    return "".join(o)


def detectors(failed=((1, 0),)):
    """Inductive loops before each stop line. failed: (intersection, approach) pairs drawn with a red cross."""
    o = []
    for i, xi in enumerate(XS):
        loops = [  # (approach id, x0, y0, x1, y1)
            (0, xi - ROADW - 13, 0.8, xi - ROADW - 9.5, 3.7), (0, xi - ROADW - 13, 5.3, xi - ROADW - 9.5, 8.2),
            (1, xi + ROADW + 9.5, -3.7, xi + ROADW + 13, -0.8), (1, xi + ROADW + 9.5, -8.2, xi + ROADW + 13, -5.3),
            (2, xi - 6.0, -ROADW - 13, xi - 3.0, -ROADW - 9.5), (3, xi + 3.0, ROADW + 9.5, xi + 6.0, ROADW + 13)]
        for ap, x0, y0, x1, y1 in loops:
            bad = (i, ap) in failed and y0 > 4
            col = RED if bad else "#4dd0c4"
            o.append(quad(x0, y0, x1, y1, fill="none", stroke=col, sw=2.2))
            if bad:
                a, b, c, d = P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)
                o.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{c[0]:.1f}" y2="{c[1]:.1f}" stroke="{RED}" stroke-width="3"/>')
                o.append(f'<line x1="{b[0]:.1f}" y1="{b[1]:.1f}" x2="{d[0]:.1f}" y2="{d[1]:.1f}" stroke="{RED}" stroke-width="3"/>')
    return "".join(o)


def building_list():
    import random
    rnd = random.Random(7)
    out = []
    for x0, y0, x1, y1 in blocks():
        back = y1 <= -ROADW
        xa, xb, ya, yb = x0 + 3, x1 - 3, y0 + 3, y1 - 3
        x = xa
        while x < xb - 6:
            w = min(rnd.uniform(9, 15), xb - x)
            if back:
                h = rnd.uniform(12, 24); d = rnd.uniform(12, 20)
                col = rnd.choice(["#d9c9a8", "#cdbb98", "#e3d6bd", "#b9c4cc", "#c8b38e"])
                out.append(("bld", (x, yb - d - 2, 0, x + w, yb - 2, h), col))
            else:
                h = rnd.uniform(4, 8); d = rnd.uniform(9, 13)
                col = rnd.choice(["#efe3cc", "#e6d5b5", "#f3ead9"])
                out.append(("bld", (x, ya + 4, 0, x + w, ya + 4 + d, h), col))
            x += w + rnd.uniform(3, 6)
        # palms along the kerb facing Olaya
        yy = y1 - 2.6 if back else y0 + 2.6
        xx = x0 + 6
        while xx < x1 - 4:
            out.append(("palm", (xx, yy), None)); xx += 11
    return out


def palm(x, y):
    bx, by = P(x, y, 0); tx, ty = P(x, y, 7.5)
    o = [f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#8d6e4f" stroke-width="3.2" stroke-linecap="round"/>']
    for a in range(0, 360, 45):
        r = math.radians(a); ex, ey = tx + 15 * math.cos(r), ty + 7 * math.sin(r) + 4
        cx, cy = tx + 8 * math.cos(r), ty - 6 + 3 * math.sin(r)
        o.append(f'<path d="M{tx:.1f},{ty:.1f} Q{cx:.1f},{cy:.1f} {ex:.1f},{ey:.1f}" stroke="#4f8a3a" stroke-width="3.4" fill="none" stroke-linecap="round"/>')
    return "".join(o)


# ---------------------------------------------------------------- objects
def car(x, y, dx, dy, col):
    L, Wd = 4.4, 1.9
    if dx:
        x0, x1, y0, y1 = x - L / 2, x + L / 2, y - Wd / 2, y + Wd / 2
        cx0, cx1 = (x - 0.9, x + 1.0) if dx > 0 else (x - 1.0, x + 0.9)
        cab = (cx0, y0 + 0.15, 1.25, cx1, y1 - 0.15, 1.95)
    else:
        x0, x1, y0, y1 = x - Wd / 2, x + Wd / 2, y - L / 2, y + L / 2
        cy0, cy1 = (y - 0.9, y + 1.0) if dy > 0 else (y - 1.0, y + 0.9)
        cab = (x0 + 0.15, cy0, 1.25, x1 - 0.15, cy1, 1.95)
    return box(x0, y0, 0.25, x1, y1, 1.25, col, stroke=shade(col, 0.45)) + box(*cab, "#a9c6d8", stroke="#55687a")


def signal_pole(x, y, state, arm_to=None):
    bx, by = P(x, y, 0); tx, ty = P(x, y, 7.2)
    o = [f'<ellipse cx="{bx:.1f}" cy="{by:.1f}" rx="5" ry="2.5" fill="#00000030"/>',
         f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#3a3f45" stroke-width="3.4"/>']
    hx, hy = tx, ty - 4
    o.append(f'<rect x="{hx - 8:.1f}" y="{hy - 30:.1f}" width="16" height="36" rx="4" fill="#23272b" stroke="#111" stroke-width="1"/>')
    for k, (c, on) in enumerate(((RED, state == "R"), (AMBER, state == "Y"), (GREEN, state == "G"))):
        cy = hy - 23 + k * 11
        fill = c if on else "#40464c"
        glow = f'<circle cx="{hx:.1f}" cy="{cy:.1f}" r="9" fill="{c}" fill-opacity="0.30"/>' if on else ""
        o.append(glow + f'<circle cx="{hx:.1f}" cy="{cy:.1f}" r="4.3" fill="{fill}"/>')
    return "".join(o)


def rsu(x, y):
    o = [box(x - 0.8, y - 0.6, 0, x + 0.8, y + 0.6, 1.9, "#c9ced3")]
    bx, by = P(x, y, 1.9); tx, ty = P(x, y, 6.2)
    o.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#6b737b" stroke-width="2.4"/>')
    o.append(f'<rect x="{tx - 5:.1f}" y="{ty - 6:.1f}" width="10" height="8" rx="1.5" fill="#eceff1" stroke="#6b737b"/>')
    for r in (9, 15, 21):
        o.append(f'<path d="M{tx - r * .7:.1f},{ty - 6 - r * .55:.1f} A{r},{r} 0 0 1 {tx + r * .7:.1f},{ty - 6 - r * .55:.1f}" '
                 f'stroke="{TEAL}" stroke-width="2.2" fill="none" stroke-linecap="round"/>')
    return "".join(o)


def poles_for(i, xi, sig):
    c = ROADW + 1.6
    return [((xi - c, c), sig["EW"]), ((xi + c, -c), sig["EW"]), ((xi + c, c), sig["NS"]), ((xi - c, -c), sig["NS"])]


# ---------------------------------------------------------------- overlays
def badge(cx, cy, label, r=36, active=True):
    col = TEAL if active else "#9aa5ad"
    o = [f'<circle cx="{cx:.1f}" cy="{cy + 4:.1f}" r="{r}" fill="#00000022"/>',
         f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="white" stroke="{col}" stroke-width="3.5"/>']
    # small network glyph: 3-4-2 nodes
    layers = [(-15, 3), (0, 4), (15, 2)]
    nodes = [[(cx + dx, cy + (k - (n - 1) / 2) * 8.5) for k in range(n)] for dx, n in layers]
    for a, b in zip(nodes[:-1], nodes[1:]):
        for p in a:
            for q in b:
                o.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{TEAL_L}" stroke-width="1.1"/>')
    for layer in nodes:
        for p in layer:
            o.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="2.8" fill="{col}"/>')
    o.append(f'<rect x="{cx - 54:.1f}" y="{cy + r + 4:.1f}" width="108" height="30" rx="15" fill="{col}"/>')
    o.append(text(cx, cy + r + 26, label, 20, "white", "middle", "bold"))
    return "".join(o)


def arrow_head(x, y, ang, col, size=13):
    a1, a2 = ang + math.radians(152), ang - math.radians(152)
    return poly([(x, y), (x + size * math.cos(a1), y + size * math.sin(a1)), (x + size * math.cos(a2), y + size * math.sin(a2))], col)


def qbez(p0, c, p1, t):
    return ((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0],
            (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1])


def arc(p0, p1, bend, col, width=3.2, dash=None, head=True, t0=0.0, t1=1.0):
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]; n = math.hypot(dx, dy)
    c = (mx - dy / n * bend, my + dx / n * bend)
    a, b = qbez(p0, c, p1, t0), qbez(p0, c, p1, t1)
    # sub-curve control point for [t0, t1]
    cc = ((1 - t1) * ((1 - t0) * p0[0] + t0 * c[0]) + t1 * ((1 - t0) * c[0] + t0 * p1[0]),
          (1 - t1) * ((1 - t0) * p0[1] + t0 * c[1]) + t1 * ((1 - t0) * c[1] + t0 * p1[1]))
    d = f'stroke-dasharray="{dash}"' if dash else ""
    o = f'<path d="M{a[0]:.1f},{a[1]:.1f} Q{cc[0]:.1f},{cc[1]:.1f} {b[0]:.1f},{b[1]:.1f}" stroke="{col}" stroke-width="{width}" fill="none" stroke-linecap="round" {d}/>'
    if head:
        e = qbez(p0, c, p1, t1 - 0.02)
        o += arrow_head(b[0], b[1], math.atan2(b[1] - e[1], b[0] - e[0]), col)
    return o, c


def envelope(x, y, col=TEAL, s=1.0):
    w, h = 26 * s, 18 * s
    return (f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" fill="white" stroke="{col}" stroke-width="2.2"/>'
            f'<path d="M{x - w / 2 + 1:.1f},{y - h / 2 + 1:.1f} L{x:.1f},{y + 1.5 * s:.1f} L{x + w / 2 - 1:.1f},{y - h / 2 + 1:.1f}" stroke="{col}" stroke-width="2" fill="none"/>')


def clock(x, y, col="#7a5a00"):
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="#fff8e1" stroke="{col}" stroke-width="2"/>'
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y - 7:.1f}" stroke="{col}" stroke-width="2"/>'
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + 5:.1f}" y2="{y + 2:.1f}" stroke="{col}" stroke-width="2"/>')


def bolt(x, y):
    return poly([(x - 3, y - 14), (x + 7, y - 14), (x + 1, y - 2), (x + 8, y - 2), (x - 6, y + 15), (x - 1, y + 2), (x - 7, y + 2)],
                "#ffcc00", "#b26a00", 1.5)


# ---------------------------------------------------------------- panel (b)
SUB = lambda a, b: f"{a}<tspan font-size='15' dy='5'>{b}</tspan><tspan dx='4' dy='-5'>"


def rbox(x, y, w, title, lines=(), fill="#f4f6f7", stroke="#8c979f", dash=None, h=None):
    h = h or (50 + 28 * len(lines) + (8 if lines else 0))
    d = f'stroke-dasharray="{dash}"' if dash else ""
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.8" {d}/>',
         text(x + w / 2, y + 34, title, 24, INK, "middle", "bold")]
    for k, ln in enumerate(lines):
        o.append(text(x + w / 2, y + 66 + k * 28, ln, 21, "#4b5560", "middle"))
    return "".join(o), h


def varrow(x, y0, y1, col="#5d6870"):
    return (f'<line x1="{x}" y1="{y0}" x2="{x}" y2="{y1 - 9}" stroke="{col}" stroke-width="2.6"/>'
            + arrow_head(x, y1, math.pi / 2, col, 13))


def panel_b(gate_on=True):
    X, Wd, lw = 1700, 670, 325
    L, R = X + lw / 2, X + Wd - lw / 2
    o = [f'<rect x="{X - 18}" y="140" width="{Wd + 36}" height="1025" rx="16" fill="#fbfcfc" stroke="#d5dbdf" stroke-width="1.5"/>',
         text(X - 16, 112, "(b) Inside each agent (one shared policy)", 27, INK, "start", "bold")]
    y = 160
    a, h1 = rbox(X, y, lw, "Local detectors", ["queue · count · wait", "per phase, detector", "health, time since", "phase was served"])
    b, _ = rbox(X + Wd - lw, y, lw, "Neighbours' inbox", ["last message from", "each of ≤ 4 neighbours", "+ its age (late or", "lost → stays stale)"],
                fill="#e8f5f3", stroke=TEAL)
    o += [a, b]; y += h1
    o += [varrow(L, y, y + 34), varrow(R, y, y + 34)]; y += 34
    a, h2 = rbox(X, y, lw, "Phase encoder", ["shared MLP"])
    b, _ = rbox(X + Wd - lw, y, lw, "Attention", ["weighs each message"], fill="#e8f5f3", stroke=TEAL)
    o += [a, b]
    o.append(f'<line x1="{X + Wd - lw}" y1="{y + h2 / 2}" x2="{X + lw + 10}" y2="{y + h2 / 2}" stroke="#5d6870" stroke-width="2.6"/>'
             + arrow_head(X + lw, y + h2 / 2, math.pi, "#5d6870", 13))
    y += h2
    o += [varrow(L, y, y + 40)]
    o.append(f'<path d="M{L},{y + 14} L{R - 50},{y + 14} L{R - 50},{y + 31}" stroke="#5d6870" stroke-width="2.6" fill="none"/>'
             + arrow_head(R - 50, y + 40, math.pi / 2, "#5d6870", 13))
    o += [varrow(R, y, y + 40)]; y += 40
    a, h3 = rbox(X, y, lw, "Actor", [SUB("next phase a", "i,t") + "</tspan>", "(safety rules apply)"], fill="#fff6e0", stroke="#d9a400")
    b, _ = rbox(X + Wd - lw, y, lw, "Send gate", [SUB("g", "i,t") + "~ Bernoulli</tspan>", "1 = send · 0 = silent"],
                fill="#e8f5f3", stroke=TEAL)
    o += [a, b]
    gx, gy = X + Wd - 34, y + 28
    o.append(f'<circle cx="{gx - 14}" cy="{gy}" r="4" fill="{TEAL}"/><circle cx="{gx + 14}" cy="{gy}" r="4" fill="{TEAL}"/>')
    o.append(f'<line x1="{gx - 14}" y1="{gy}" x2="{gx + 14 if gate_on else gx + 10}" y2="{gy if gate_on else gy - 13}" stroke="{TEAL}" stroke-width="3" stroke-linecap="round"/>')
    y += h3
    o += [varrow(L, y, y + 38, "#d9a400"), varrow(R, y, y + 38, TEAL)]; y += 38
    o.append(text(L, y + 22, "signal head", 21, "#9a7300", "middle", "bold"))
    o.append(text(R, y + 22, "neighbours (V2X)", 21, TEAL_D, "middle", "bold"))
    y += 48
    a, h4 = rbox(X, y, Wd, "Centralised critic (training only)", ["mean embedding of all agents (MAPPO-style)"],
                 fill="white", dash="8,6"); o.append(a); y += h4 + 18
    a, h5 = rbox(X, y, Wd, "Reward (training only)",
                 [SUB("r", "i") + "= −q/20 − β·min(s/120, 5) − λ·b</tspan>",
                  "+ ¼ × mean reward of neighbours",
                  "queues · starvation · messages · cooperation"], fill="white", dash="8,6"); o.append(a); y += h5 + 18
    a, h6 = rbox(X, y, Wd, "Random degradation in every episode",
                 [SUB("detector failure p", "f") + "∈ [0, 0.3] · noise σ ∈ [0, 0.2]</tspan>",
                  "V2X delay d ∈ {0,…,3} steps · " + SUB("loss p", "l") + "∈ [0, 0.3]</tspan>"],
                 fill="#fff4f2", stroke="#e57368"); o.append(a); y += h6 + 26
    o.append(text(X, y, "Every 5 s · yellow 3 s · green 10–90 s", 21, META))
    o.append(text(X, y + 30, "22,883 parameters shared by 33 agents", 21, META))
    return "".join(o)


# ---------------------------------------------------------------- assembly
BADGE_Z = 31.0


def badge_xy(i):
    return P(XS[i], 0, BADGE_Z)


def legend(x, y):
    o = [f'<rect x="{x}" y="{y}" width="1580" height="96" rx="12" fill="white" stroke="#d5dbdf" stroke-width="1.5"/>']
    items = []
    cx = x + 26; cy = y + 34
    # signal
    o.append(f'<rect x="{cx - 7}" y="{cy - 16}" width="14" height="32" rx="3" fill="#23272b"/>'
             f'<circle cx="{cx}" cy="{cy - 8}" r="3.6" fill="{RED}"/><circle cx="{cx}" cy="{cy + 1}" r="3.6" fill="#40464c"/>'
             f'<circle cx="{cx}" cy="{cy + 10}" r="3.6" fill="{GREEN}"/>')
    o.append(text(cx + 18, cy + 6, "signal head", 21))
    cx += 165
    o.append(f'<rect x="{cx - 12}" y="{cy - 8}" width="24" height="16" fill="none" stroke="#4dd0c4" stroke-width="2.4"/>')
    o.append(text(cx + 20, cy + 6, "loop detector", 21))
    cx += 190
    o.append(f'<rect x="{cx - 12}" y="{cy - 8}" width="24" height="16" fill="none" stroke="{RED}" stroke-width="2.4"/>'
             f'<line x1="{cx - 12}" y1="{cy - 8}" x2="{cx + 12}" y2="{cy + 8}" stroke="{RED}" stroke-width="2.4"/>'
             f'<line x1="{cx + 12}" y1="{cy - 8}" x2="{cx - 12}" y2="{cy + 8}" stroke="{RED}" stroke-width="2.4"/>')
    o.append(text(cx + 20, cy + 6, "failed detector", 21))
    cx += 215
    o.append(f'<circle cx="{cx}" cy="{cy}" r="15" fill="white" stroke="{TEAL}" stroke-width="2.6"/>'
             f'<circle cx="{cx - 5}" cy="{cy - 3}" r="2.4" fill="{TEAL}"/><circle cx="{cx + 5}" cy="{cy - 3}" r="2.4" fill="{TEAL}"/><circle cx="{cx}" cy="{cy + 5}" r="2.4" fill="{TEAL}"/>')
    o.append(text(cx + 24, cy + 6, "RL agent", 21))
    cx += 185
    a, _ = arc((cx - 20, cy), (cx + 30, cy), 0.01, TEAL, 3)
    o.append(a); o.append(text(cx + 42, cy + 6, "message sent", 21))
    cx += 225
    a, _ = arc((cx - 20, cy), (cx + 30, cy), 0.01, TEAL, 3, "9,7")
    o.append(a); o.append(text(cx + 42, cy + 6, "delayed", 21))
    cx += 170
    a, _ = arc((cx - 20, cy), (cx + 30, cy), 0.01, "#8c979f", 3, "3,6")
    o.append(a); o.append(text(cx + 42, cy + 6, "lost / not sent", 21))
    o.append(text(x + 26, y + 82, "Queues build on red approaches and clear on green; each agent picks its next green every 5 s.", 20, META))
    return "".join(o)


def draw(t=None, panel=True, width=W, height=H, tr=None):
    ts = 41.0 if t is None else t
    if tr is None:
        tr = Traffic()
    tr.run_to(ts)
    sigs = [signal(i, ts) for i in range(len(XS))]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {W} {H}">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         '<defs><clipPath id="sc"><rect x="40" y="140" width="1610" height="1025" rx="16"/></clipPath></defs>',
         '<g clip-path="url(#sc)">', ground(), detectors()]
    # street names
    nx, ny = P(X0 + 4, 0)
    o.append(text(nx, ny, "OLAYA STREET", 19, "#ffffffcc", "start", "bold",
                  extra=f'transform="rotate(30 {nx:.1f} {ny:.1f}) translate(0 -14)" letter-spacing="3"'))
    # depth-sorted 3D objects
    objs = []
    for kind, g, col in building_list():
        if kind == "bld":
            x0, y0, z0, x1, y1, z1 = g
            objs.append((x0 + y0 + 0.5 * (x1 - x0 + y1 - y0), box(x0, y0, z0, x1, y1, z1, col, windows=y1 <= -ROADW)))
        else:
            objs.append((g[0] + g[1], palm(*g)))
    for ln in tr.lanes:
        for c in ln.cars:
            x, y = ln.xy(c["s"])
            objs.append((x + y, car(x, y, ln.d[0], ln.d[1], c["col"])))
    for i, xi in enumerate(XS):
        for (px, py), st in poles_for(i, xi, sigs[i]):
            objs.append((px + py + 0.1, signal_pole(px, py, st)))
        objs.append((xi - 14 - 13, rsu(xi - 14, -13.5)))
    for _, s in sorted(objs, key=lambda z: z[0]):
        o.append(s)

    # sensing / actuation links for each agent
    for i, xi in enumerate(XS):
        bx, by = badge_xy(i)
        rx, ry = P(xi - 14, -13.5, 7.6)
        o.append(f'<line x1="{rx:.1f}" y1="{ry - 24:.1f}" x2="{bx - 18:.1f}" y2="{by + 34:.1f}" stroke="{TEAL}" stroke-width="2" stroke-dasharray="5,5"/>')
    # V2X / I2I messages between agents
    B = [badge_xy(i) for i in range(len(XS))]
    def shrink(p, q, r=44):
        dx, dy = q[0] - p[0], q[1] - p[1]; n = math.hypot(dx, dy)
        return (p[0] + dx / n * r, p[1] + dy / n * r), (q[0] - dx / n * r, q[1] - dy / n * r)
    a0, a1 = shrink(B[0], B[1]); s1, c1 = arc(a0, a1, -70, TEAL, 3.6)
    o.append(s1); m = qbez(a0, c1, a1, 0.5)
    o.append(envelope(*(m if t is None else qbez(a0, c1, a1, min(1.0, (t % 4.0) / 3.0)))))
    o.append(text(m[0] - 14, m[1] - 24, "m<tspan font-size='13' dy='5'>1</tspan><tspan dx='5' dy='-5'>sent (g = 1)</tspan>", 22, TEAL_D, "middle", "bold", halo=True))
    a0, a1 = shrink(B[1], B[0]); s2, c2 = arc(a0, a1, -70, "#8c979f", 3.0, "3,7", t1=0.42, head=False)
    o.append(s2); s3, _ = arc(a0, a1, -70, "#8c979f", 3.0, "3,7", t0=0.62)
    o.append(s3); m = qbez(a0, c2, a1, 0.52); o.append(bolt(m[0], m[1]))
    if t is not None and (t + 0.7) % 5.0 < 2.0:   # the lost message travels to the break and vanishes
        o.append(envelope(*qbez(a0, c2, a1, 0.5 * ((t + 0.7) % 5.0) / 2.0), col="#8c979f"))
    o.append(text(m[0] - 10, m[1] + 38, "lost (p<tspan font-size='12' dy='4'>l</tspan><tspan dy='-4'>)</tspan>", 22, "#b26a00", "middle", "bold", halo=True))
    a0, a1 = shrink(B[2], B[1]); s4, c4 = arc(a0, a1, 70, TEAL, 3.6, "10,7")
    o.append(s4); m = qbez(a0, c4, a1, 0.5); o.append(clock(m[0] + 24, m[1] - 14))
    if t is None:
        o.append(envelope(m[0], m[1]))
    else:                                   # slower trip with a pause at the clock: the message arrives late
        u = (t + 1.5) % 6.0
        f = u / 2.0 * 0.5 if u < 2 else 0.5 if u < 4 else 0.5 + (u - 4) / 2.0 * 0.5
        o.append(envelope(*qbez(a0, c4, a1, f)))
    o.append(text(m[0] + 40, m[1] - 34, "delayed by d steps", 22, "#7a5a00", "middle", "bold", halo=True))
    a0, a1 = shrink(B[1], B[2]); s5, c5 = arc(a0, a1, 70, "#b7c0c6", 2.6, "3,7", head=False)
    o.append(s5); m = qbez(a0, c5, a1, 0.5)
    o.append(f'<circle cx="{m[0]:.1f}" cy="{m[1]:.1f}" r="13" fill="white" stroke="#8c979f" stroke-width="2"/>'
             f'<line x1="{m[0] - 6:.1f}" y1="{m[1] - 6:.1f}" x2="{m[0] + 6:.1f}" y2="{m[1] + 6:.1f}" stroke="#8c979f" stroke-width="2.4"/>'
             f'<line x1="{m[0] + 6:.1f}" y1="{m[1] - 6:.1f}" x2="{m[0] - 6:.1f}" y2="{m[1] + 6:.1f}" stroke="#8c979f" stroke-width="2.4"/>')
    o.append(text(m[0] - 10, m[1] + 38, "gate closed (g = 0): silent", 22, "#4b5560", "middle", "bold", halo=True))
    for i in range(len(XS)):
        o.append(badge(*B[i], f"Agent {i + 1}"))
    # callouts
    bx, by = B[0]
    rx, ry = P(XS[0] - 14, -13.5, 7.6)
    o.append(text(bx - 48, by - 12, "observe o<tspan font-size='13' dy='5'>t</tspan><tspan dx='5' dy='-5'>· act a</tspan><tspan font-size='13' dy='5'>t</tspan>", 22, TEAL_D, "end", "bold", halo=True))
    dx, dy = P(XS[1] - ROADW - 11.2, 6.8)
    o.append(f'<line x1="{dx:.1f}" y1="{dy + 6:.1f}" x2="{dx - 110:.1f}" y2="{dy + 160:.1f}" stroke="{RED}" stroke-width="2"/>')
    o.append(text(dx - 110, dy + 184, "failed detector (p<tspan font-size='12' dy='4'>f</tspan><tspan dy='-4'>): the agent still knows</tspan>", 22, RED, "middle", "bold", halo=True))
    o.append(text(dx - 110, dy + 214, "how long each phase has waited", 22, RED, "middle", "bold", halo=True))
    rx2, ry2 = P(XS[2] - 14, -13.5, 0)
    o.append(text(rx2 + 4, ry2 + 30, "RSU + signal controller", 22, INK, "middle", "bold", halo=True))
    o.append('</g><rect x="40" y="140" width="1610" height="1025" rx="16" fill="none" stroke="#d5dbdf" stroke-width="1.5"/>')
    o.append(text(44, 112, "(a) Olaya corridor: one agent per signalised intersection", 27, INK, "start", "bold"))
    o.append(legend(40, 1188))
    if panel:
        o.append(panel_b())
    o.append("</svg>")
    return "".join(o)


if __name__ == "__main__":
    # python demo/system_model_scene.py out.svg   -> the still figure (convert with rsvg-convert or Inkscape)
    # python demo/system_model_scene.py out.mp4   -> the 24 s animation (needs rsvg-convert and ffmpeg)
    import subprocess, sys
    out = sys.argv[1] if len(sys.argv) > 1 else "system_model.svg"
    if not out.endswith(".mp4"):
        open(out, "w").write(draw())
    else:
        FPS, T0, DUR = 24, 30.0, 24.0
        tr = Traffic()
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        for k in range(int(DUR * FPS)):
            svg = draw(T0 + k / FPS, tr=tr)
            ff.stdin.write(subprocess.run(["rsvg-convert", "-w", "1920", "-h", "1080"], input=svg.encode(),
                                          capture_output=True, check=True).stdout)
        ff.stdin.close(); ff.wait()
