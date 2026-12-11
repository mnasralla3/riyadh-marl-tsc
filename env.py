"""Multi-agent SUMO environment for the Riyadh Olaya corridor.

Each signalised junction is an agent. Every DT seconds an agent picks one of its
green phases and decides whether to broadcast a status message to its neighbours.
Phase changes insert a yellow interval. Detectors can fail (per-episode dropout)
or be noisy, and messages travel over a V2X channel with latency and loss.
"""
import os, collections
import numpy as np

import sumo
os.environ.setdefault("SUMO_HOME", sumo.SUMO_HOME)
try:
    import libsumo as traci  # much faster, same API
    LIBSUMO = True
except ImportError:  # pragma: no cover
    import traci
    LIBSUMO = False

MAX_PHASES = 8     # green phases per agent (padded)
N_NEIGH = 4        # neighbours that receive an agent's messages
DT = 5             # decision interval (s)
YELLOW = 3         # yellow time (s)
MIN_GREEN = 10     # minimum green (s)
MAX_GREEN = 90     # a phase is forced off after this (safety rule, also used by baselines)
PHASE_F = 6        # features per phase
MSG_F = 4          # message payload size
CTX_F = 6          # agent context features


class Agent:
    def __init__(self, tid):
        self.id = tid
        links = traci.trafficlight.getControlledLinks(tid)
        self.n_links = len(links)
        self.link_in = [l[0][0] if l else None for l in links]
        self.link_out = [l[0][1] if l else None for l in links]
        self.in_lanes = sorted({x for x in self.link_in if x})
        prog = traci.trafficlight.getAllProgramLogics(tid)[0]
        greens = []
        for p in prog.phases:
            s = p.state
            if "y" in s or ("G" not in s and "g" not in s):
                continue
            if s not in greens:
                greens.append(s)
        self.greens = greens[:MAX_PHASES]
        # lanes served by each phase (index into in_lanes)
        self.phase_lanes = []
        for s in self.greens:
            ls = {self.link_in[j] for j, c in enumerate(s) if c in "Gg" and self.link_in[j]}
            self.phase_lanes.append([i for i, l in enumerate(self.in_lanes) if l in ls])
        self.phase_out = []
        for s in self.greens:
            self.phase_out.append([(self.link_in[j], self.link_out[j]) for j, c in enumerate(s)
                                   if c in "Gg" and self.link_in[j]])
        self.cur = 0
        self.green_time = 0
        self.pending = None
        self.ystep = 0
        self.neigh = []
        self.last_served = np.zeros(len(self.greens))
        self.last_sent = np.zeros(MSG_F, np.float32)
        self.last_sent_t = -1e9

    def yellow_state(self, a, b):
        sa, sb = self.greens[a], self.greens[b]
        return "".join("y" if (x in "Gg" and y not in "Gg") else x for x, y in zip(sa, sb))


class CorridorEnv:
    def __init__(self, net, routes, horizon=3600, seed=0, fault_p=0.0, noise=0.0,
                 v2x_delay=0, v2x_loss=0.0, extra_args=()):
        self.net, self.routes, self.horizon, self.seed = net, routes, horizon, seed
        self.fault_p, self.noise, self.v2x_delay, self.v2x_loss = fault_p, noise, v2x_delay, v2x_loss
        self.extra = list(extra_args)
        self.started = False

    # ---------- lifecycle ----------
    def reset(self, seed=None, routes=None, **stress):
        if seed is not None:
            self.seed = seed
        if routes is not None:
            self.routes = routes
        for k, v in stress.items():
            setattr(self, k, v)
        self.rng = np.random.default_rng(self.seed)
        args = [os.path.join(os.environ["SUMO_HOME"], "bin", "sumo"), "-n", self.net, "-r", self.routes,
                "--seed", str(self.seed), "--time-to-teleport", "300", "--no-warnings", "--no-step-log",
                "--waiting-time-memory", "3600", "--duration-log.disable"] + self.extra
        if self.started:
            traci.close()
        traci.start(args)
        self.started = True
        self.agents = [Agent(t) for t in sorted(traci.trafficlight.getIDList())]
        self.agents = [a for a in self.agents if len(a.greens) >= 2]
        self.ids = [a.id for a in self.agents]
        self.idx = {a.id: i for i, a in enumerate(self.agents)}
        self._neighbours()
        for a in self.agents:
            traci.trafficlight.setRedYellowGreenState(a.id, a.greens[0])
        # detector faults are drawn per episode: a failed lane reports nothing
        self.failed = {a.id: self.rng.random(len(a.in_lanes)) < self.fault_p for a in self.agents}
        self.msg_queue = collections.deque()
        self.t = 0
        self.inbox = {a.id: {} for a in self.agents}
        self.n_sent = 0
        self.n_decisions = 0
        return self.observe()

    def close(self):
        if self.started:
            traci.close()
            self.started = False

    def _neighbours(self):
        pos = {}
        for a in self.agents:
            pos[a.id] = np.mean([traci.lane.getShape(l)[-1] for l in a.in_lanes], axis=0)
        for a in self.agents:
            d = sorted((float(np.linalg.norm(pos[a.id] - pos[b.id])), b.id) for b in self.agents if b is not a)
            a.neigh = [b for dist, b in d[:N_NEIGH] if dist < 1000]
        self.pos = pos

    # ---------- sensing ----------
    def _lanes(self, a):
        """Detector readings for an agent's incoming lanes (with faults and noise)."""
        n = len(a.in_lanes)
        q = np.zeros(n, np.float32); v = np.zeros(n, np.float32); w = np.zeros(n, np.float32)
        ok = ~self.failed[a.id]
        for i, l in enumerate(a.in_lanes):
            if not ok[i]:
                continue
            q[i] = traci.lane.getLastStepHaltingNumber(l)
            v[i] = traci.lane.getLastStepVehicleNumber(l)
            w[i] = traci.lane.getWaitingTime(l)
        if self.noise > 0 and ok.any():
            f = 1 + self.noise * self.rng.standard_normal(ok.sum())
            q[ok] = np.clip(q[ok] * f, 0, None); v[ok] = np.clip(v[ok] * f, 0, None)
        return q, v, w, ok.astype(np.float32)

    def observe(self):
        """Per agent: phase features (MAX_PHASES x PHASE_F), phase mask, context, inbox."""
        obs = {}
        for a in self.agents:
            q, v, w, ok = self._lanes(a)
            P = np.zeros((MAX_PHASES, PHASE_F), np.float32)
            for k, idx in enumerate(a.phase_lanes):
                if idx:
                    P[k, 0] = q[idx].sum() / 20.0
                    P[k, 1] = v[idx].sum() / 30.0
                    P[k, 2] = min(w[idx].max() / 120.0, 5.0)
                    P[k, 3] = ok[idx].mean()
                P[k, 4] = min((self.t - a.last_served[k]) / 120.0, 5.0)   # detector-free starvation age
                P[k, 5] = 1.0 if k == a.cur else 0.0
            mask = np.zeros(MAX_PHASES, np.float32); mask[:len(a.greens)] = 1.0
            summ = np.array([q.sum() / 40.0, v.sum() / 60.0, min(w.max(initial=0) / 120.0, 5.0), ok.mean()], np.float32)
            a.summary = summ
            ctx = np.array([min(a.green_time / 60.0, 2.0), len(a.greens) / MAX_PHASES,
                            float(np.abs(summ - a.last_sent).sum()),              # change since last broadcast
                            min((self.t - a.last_sent_t) / 120.0, 5.0),           # time since last broadcast
                            ok.mean(), self.t / max(self.horizon, 1)], np.float32)
            M = np.zeros((N_NEIGH, MSG_F + 1), np.float32); Mm = np.zeros(N_NEIGH, np.float32)
            for j, b in enumerate(a.neigh):
                if b in self.inbox[a.id]:
                    payload, tr = self.inbox[a.id][b]
                    M[j, :MSG_F] = payload
                    M[j, MSG_F] = min((self.t - tr) / 60.0, 5.0)                   # age of information
                    Mm[j] = 1.0
            obs[a.id] = dict(P=P, mask=mask, ctx=ctx, M=M, Mm=Mm)
        return obs

    # ---------- V2X ----------
    def _broadcast(self, a):
        a.last_sent = a.summary.copy(); a.last_sent_t = self.t
        self.n_sent += 1
        for r in a.neigh:
            if self.rng.random() < self.v2x_loss:
                continue
            self.msg_queue.append((self.t + self.v2x_delay * DT, a.id, r, a.summary.copy()))

    def _deliver(self):
        keep = collections.deque()
        while self.msg_queue:
            m = self.msg_queue.popleft()
            if m[0] <= self.t:
                self.inbox[m[2]][m[1]] = (m[3], m[0])
            else:
                keep.append(m)
        self.msg_queue = keep

    # ---------- dynamics ----------
    def step(self, actions, send=None, dt=DT):
        """actions: id -> phase index; send: id -> bool. Returns obs, rewards, done."""
        send = send or {}
        for a in self.agents:
            self.n_decisions += 1
            if send.get(a.id, False):
                self._broadcast(a)
            if a.pending is not None:                              # a yellow is running: let it finish
                continue                                           # (only possible when dt < YELLOW)
            k = int(actions.get(a.id, a.cur))
            if k >= len(a.greens):
                k = a.cur
            if a.green_time >= MAX_GREEN and k == a.cur:          # max-green safety rule
                k = (a.cur + 1) % len(a.greens)
            if k != a.cur and a.green_time >= MIN_GREEN:
                a.pending = k; a.ystep = YELLOW
                traci.trafficlight.setRedYellowGreenState(a.id, a.yellow_state(a.cur, k))
        for s in range(dt):
            for a in self.agents:
                if a.pending is not None:
                    a.ystep -= 1
                    if a.ystep <= 0:
                        a.cur, a.pending, a.green_time = a.pending, None, 0
                        traci.trafficlight.setRedYellowGreenState(a.id, a.greens[a.cur])
                else:
                    a.green_time += 1
                    a.last_served[a.cur] = self.t
            traci.simulationStep()
            self.t += 1
        self._deliver()
        obs = self.observe()
        rew = {}
        for a in self.agents:
            hq = np.array([traci.lane.getLastStepHaltingNumber(l) for l in a.in_lanes], np.float32)
            starve = 0.0
            for k, idx in enumerate(a.phase_lanes):
                if idx and hq[idx].sum() > 0:
                    starve = max(starve, float(self.t - a.last_served[k]))
            rew[a.id] = (float(hq.sum()), starve)   # true queue, longest unserved wait of a non-empty phase
        return obs, rew, self.t >= self.horizon

    # ---------- baselines ----------
    def actuated(self, max_gap=None, max_green=None, approach=None):
        """Gap-based actuated control driven by this environment's (fault-prone) detectors.

        Mirrors SUMO's actuated logic: a green phase runs at least MIN_GREEN s and at most `max_green` s.
        After the minimum it is extended while a working detector on a served lane sees a vehicle moving
        towards the stop line that will reach it within `max_gap` s (speed > `approach` m/s); otherwise
        it gaps out and the next phase in sequence with a waiting or approaching vehicle gets green.
        A failed detector is placed on recall (assumed to always call and extend), the usual fail-safe
        in field controllers. Detector noise randomly drops or adds a call.
        """
        max_gap = float(os.environ.get("ACT_GAP", 3.0)) if max_gap is None else max_gap
        max_green = float(os.environ.get("ACT_MAXG", 50)) if max_green is None else max_green
        approach = float(os.environ.get("ACT_APPR", 2.0)) if approach is None else approach
        act = {}
        for a in self.agents:
            if a.green_time < MIN_GREEN or a.pending is not None:
                act[a.id] = a.cur
                continue
            ok = ~self.failed[a.id]
            ext = np.zeros(len(a.in_lanes), bool); call = np.zeros(len(a.in_lanes), bool)
            for i, l in enumerate(a.in_lanes):
                if not ok[i]:
                    ext[i] = call[i] = True
                    continue
                L = traci.lane.getLength(l)
                for v in traci.lane.getLastStepVehicleIDs(l):
                    call[i] = True
                    sp = traci.vehicle.getSpeed(v)
                    if sp > approach and (L - traci.vehicle.getLanePosition(v)) / sp <= max_gap + 2.0:
                        ext[i] = True
                        break
                if self.noise > 0 and self.rng.random() < self.noise / 2:
                    ext[i] = not ext[i]
            served = a.phase_lanes[a.cur]
            if a.green_time < max_green and served and ext[served].any():
                act[a.id] = a.cur
                continue
            nxt = a.cur
            for s in range(1, len(a.greens)):
                k = (a.cur + s) % len(a.greens)
                if a.phase_lanes[k] and call[a.phase_lanes[k]].any():
                    nxt = k
                    break
            act[a.id] = nxt
        return act

    def max_pressure(self):
        act = {}
        for a in self.agents:
            if a.green_time < MIN_GREEN:
                act[a.id] = a.cur
                continue
            ok = ~self.failed[a.id]
            qin = {l: (traci.lane.getLastStepHaltingNumber(l) if ok[i] else 0.0) for i, l in enumerate(a.in_lanes)}
            best, bk = -1e9, a.cur
            for k, pairs in enumerate(a.phase_out):
                p = sum(qin[i] - traci.lane.getLastStepHaltingNumber(o) for i, o in pairs)
                if p > best:
                    best, bk = p, k
            act[a.id] = bk
        return act
