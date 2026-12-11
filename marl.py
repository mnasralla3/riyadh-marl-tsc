"""Shared-parameter MAPPO with fault-aware phase scoring, event-triggered V2X messaging
and a fairness (starvation) term.

Variants (set by flags):
  proposed : comm=learned, fairness beta>0, stress randomisation during training
  ippo     : comm=none,    beta=0,          no randomisation   (independent RL baseline)
  fullcomm : comm=always,  beta>0,          randomisation      (attention over neighbours every step)
  ablations: --beta 0, --comm none/always, --no-rand
"""
import os, sys, json, time, glob, argparse, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from env import CorridorEnv, MAX_PHASES, PHASE_F, CTX_F, MSG_F, N_NEIGH, DT

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
H = 64


class Net(nn.Module):
    def __init__(self, comm="learned"):
        super().__init__()
        self.comm = comm
        self.msg_k = nn.Linear(MSG_F + 1, 32)
        self.msg_v = nn.Linear(MSG_F + 1, 32)
        self.q = nn.Linear(CTX_F + PHASE_F, 32)
        self.phase = nn.Sequential(nn.Linear(PHASE_F + CTX_F + 32, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh())
        self.logit = nn.Linear(H, 1)
        self.emb = nn.Sequential(nn.Linear(H + 32 + CTX_F, H), nn.Tanh())
        self.send = nn.Linear(H, 1)
        self.value = nn.Sequential(nn.Linear(2 * H, H), nn.Tanh(), nn.Linear(H, 1))

    def forward(self, P, mask, ctx, M, Mm, group=None):
        """P [B,K,F], mask [B,K], ctx [B,C], M [B,N,MSG_F+1], Mm [B,N]. group: [B] episode-step id for CTDE mean."""
        B, K, _ = P.shape
        pm = (P * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        if self.comm == "none":
            h_msg = torch.zeros(B, 32)
        else:
            q = self.q(torch.cat([ctx, pm], -1)).unsqueeze(1)                     # [B,1,32]
            k = self.msg_k(M); v = self.msg_v(M)
            s = (q * k).sum(-1) / 32 ** 0.5
            s = s.masked_fill(Mm == 0, -1e9)
            a = torch.softmax(s, -1) * (Mm.sum(-1, keepdim=True) > 0)
            h_msg = (a.unsqueeze(-1) * v).sum(1)
        x = torch.cat([P, ctx.unsqueeze(1).expand(B, K, CTX_F), h_msg.unsqueeze(1).expand(B, K, 32)], -1)
        hp = self.phase(x)
        logits = self.logit(hp).squeeze(-1).masked_fill(mask == 0, -1e9)
        hm = (hp * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        e = self.emb(torch.cat([hm, h_msg, ctx], -1))
        send_logit = self.send(e).squeeze(-1)
        if group is None:
            g = e.mean(0, keepdim=True).expand_as(e)
        else:
            sums = torch.zeros(int(group.max()) + 1, H).index_add_(0, group, e)
            cnt = torch.zeros(int(group.max()) + 1).index_add_(0, group, torch.ones(B))
            g = (sums / cnt.unsqueeze(-1))[group]
        v = self.value(torch.cat([e, g], -1)).squeeze(-1)
        return logits, send_logit, v


def stack(obs, ids):
    P = torch.tensor(np.stack([obs[i]["P"] for i in ids]))
    mask = torch.tensor(np.stack([obs[i]["mask"] for i in ids]))
    ctx = torch.tensor(np.stack([obs[i]["ctx"] for i in ids]))
    M = torch.tensor(np.stack([obs[i]["M"] for i in ids]))
    Mm = torch.tensor(np.stack([obs[i]["Mm"] for i in ids]))
    return P, mask, ctx, M, Mm


class Policy:
    """Deterministic controller used for evaluation."""
    def __init__(self, net, cfg):
        self.net, self.cfg = net, cfg

    @staticmethod
    def load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = Net(ck["cfg"]["comm"]); net.load_state_dict(ck["model"]); net.eval()
        return Policy(net, ck["cfg"])

    @torch.no_grad()
    def act(self, env, obs):
        ids = env.ids
        logits, sl, _ = self.net(*stack(obs, ids))
        a = logits.argmax(-1).numpy()
        comm = self.cfg["comm"]
        if comm == "learned":
            # broadcast decisions are sampled from the learned Bernoulli policy, as in training
            # (a 0.5 threshold silences a gate whose send probabilities stay below 0.5)
            p = torch.sigmoid(sl).numpy()
            s = env.rng.random(len(ids)) < p
            self.last_p = p
        else:
            s = np.full(len(ids), comm == "always")
        return {i: int(a[j]) for j, i in enumerate(ids)}, {i: bool(s[j]) for j, i in enumerate(ids)}


def sample_stress(rng, randomise):
    if not randomise:
        return dict(fault_p=0.0, noise=0.0, v2x_delay=0, v2x_loss=0.0)
    return dict(fault_p=float(rng.uniform(0, 0.3)), noise=float(rng.uniform(0, 0.2)),
                v2x_delay=int(rng.integers(0, 4)), v2x_loss=float(rng.uniform(0, 0.3)))


def train(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    routes = sorted(glob.glob(os.path.join(args.routes, "train_*.rou.xml")))
    cfg = dict(comm=args.comm, beta=args.beta, lam=args.lam, rand=not args.no_rand, seed=args.seed, name=args.name)
    net = Net(args.comm)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    ck_path = os.path.join(args.out, "last.pt")
    start = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["ep"] + 1
        rng = np.random.default_rng(args.seed + 1000 * start)
    log = open(os.path.join(args.out, "train_log.csv"), "a", newline="")
    lw = csv.writer(log)
    if start == 0:
        lw.writerow(["ep", "routes", "fault_p", "noise", "delay", "loss", "mean_queue", "mean_starve", "send_rate", "ret", "secs"])
    env = CorridorEnv(args.net, routes[0], horizon=args.horizon)
    t0 = time.time()
    for ep in range(start, args.episodes):
        if time.time() - t0 > args.budget:
            break
        te = time.time()
        r_file = routes[rng.integers(len(routes))]
        stress = sample_stress(rng, not args.no_rand)
        obs = env.reset(seed=int(rng.integers(1e6)), routes=r_file, **stress)
        ids = env.ids; nA = len(ids)
        neigh = [[env.idx[b] for b in env.agents[i].neigh] for i in range(nA)]
        buf = {k: [] for k in ["P", "mask", "ctx", "M", "Mm", "a", "s", "lpa", "lps", "v", "r"]}
        done = False
        qs, ss, sends = [], [], []
        while not done:
            P, mask, ctx, M, Mm = stack(obs, ids)
            with torch.no_grad():
                logits, sl, v = net(P, mask, ctx, M, Mm)
                da = torch.distributions.Categorical(logits=logits); a = da.sample()
                if args.comm == "learned":
                    ds = torch.distributions.Bernoulli(logits=sl); s = ds.sample(); lps = ds.log_prob(s)
                else:
                    s = torch.full((nA,), 1.0 if args.comm == "always" else 0.0); lps = torch.zeros(nA)
            obs, rew, done = env.step({i: int(a[j]) for j, i in enumerate(ids)},
                                       {i: bool(s[j]) for j, i in enumerate(ids)})
            q = np.array([rew[i][0] for i in ids]); st = np.array([rew[i][1] for i in ids])
            r_own = -q / 20.0 - args.beta * np.minimum(st / 120.0, 5.0) - args.lam * s.numpy()
            r = r_own + 0.25 * np.array([r_own[n].mean() if n else 0.0 for n in neigh])
            for k, x in zip(["P", "mask", "ctx", "M", "Mm", "a", "s", "lpa", "lps", "v", "r"],
                            [P, mask, ctx, M, Mm, a, s, da.log_prob(a), lps, v, torch.tensor(r, dtype=torch.float32)]):
                buf[k].append(x)
            qs.append(q.mean()); ss.append(st.mean()); sends.append(float(s.mean()))
        T = len(buf["r"])
        R = torch.stack(buf["r"]); V = torch.stack(buf["v"])
        adv = torch.zeros_like(R); last = torch.zeros(nA)
        for t in reversed(range(T)):
            nv = V[t + 1] if t + 1 < T else torch.zeros(nA)
            delta = R[t] + args.gamma * nv - V[t]
            last = delta + args.gamma * args.lam_gae * last
            adv[t] = last
        ret = adv + V
        flat = lambda k: torch.cat(buf[k], 0)
        data = {k: flat(k) for k in ["P", "mask", "ctx", "M", "Mm", "a", "s", "lpa", "lps"]}
        data["adv"] = adv.reshape(-1); data["ret"] = ret.reshape(-1)
        data["grp"] = torch.arange(T).repeat_interleave(nA)
        data["adv"] = (data["adv"] - data["adv"].mean()) / (data["adv"].std() + 1e-8)
        N = T * nA
        for _ in range(args.epochs):
            # minibatches of whole time steps so the centralised mean is well defined
            perm = torch.randperm(T)
            steps_per_mb = max(1, args.minibatch // nA)
            for i in range(0, T, steps_per_mb):
                st_idx = perm[i:i + steps_per_mb]
                idx = (st_idx.unsqueeze(1) * nA + torch.arange(nA)).reshape(-1)
                grp = torch.arange(len(st_idx)).repeat_interleave(nA)
                logits, sl, v = net(data["P"][idx], data["mask"][idx], data["ctx"][idx],
                                    data["M"][idx], data["Mm"][idx], grp)
                da = torch.distributions.Categorical(logits=logits)
                lp = da.log_prob(data["a"][idx]); ent = da.entropy().mean()
                if args.comm == "learned":
                    ds = torch.distributions.Bernoulli(logits=sl)
                    lp = lp + ds.log_prob(data["s"][idx]); ent = ent + ds.entropy().mean()
                    old = data["lpa"][idx] + data["lps"][idx]
                else:
                    old = data["lpa"][idx]
                ratio = torch.exp(lp - old)
                A = data["adv"][idx]
                pl = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = F.mse_loss(v, data["ret"][idx])
                loss = pl + 0.5 * vl - args.ent * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        secs = time.time() - te
        lw.writerow([ep, os.path.basename(r_file), round(stress["fault_p"], 3), round(stress["noise"], 3),
                     stress["v2x_delay"], round(stress["v2x_loss"], 3), round(float(np.mean(qs)), 3),
                     round(float(np.mean(ss)), 2), round(float(np.mean(sends)), 3),
                     round(float(R.sum(0).mean()), 2), round(secs, 1)])
        log.flush()
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), ep=ep, cfg=cfg), ck_path)
        if (ep + 1) % 25 == 0:
            torch.save(dict(model=net.state_dict(), ep=ep, cfg=cfg), os.path.join(args.out, f"ep{ep+1}.pt"))
        print(f"ep {ep} q={np.mean(qs):.2f} starve={np.mean(ss):.1f} send={np.mean(sends):.2f} {secs:.0f}s", flush=True)
    env.close()
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="proposed")
    ap.add_argument("--net", default="net/corridor_v2.net.xml")
    ap.add_argument("--routes", default="net/routes")
    ap.add_argument("--out", default="runs/proposed_s0")
    ap.add_argument("--comm", default="learned", choices=["learned", "always", "none"])
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--no-rand", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=1800)
    ap.add_argument("--budget", type=float, default=1e9, help="wall-clock seconds for this call")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.97)
    ap.add_argument("--lam_gae", type=float, default=0.9)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    train(ap.parse_args())
