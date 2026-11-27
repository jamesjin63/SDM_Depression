"""Continuous-time Markov multistate model for CES-D panel data (N never-positive, D positive, R remitted).

Transitions: N->D onset (a), D->R remission (b), R->D relapse (c). Closed-form P(t).
Observation: CES-D>=10 -> D; <10 -> N or R (hidden; prior history unknown at first observation).
Forward algorithm over six wave slots; log-rates = intercept + women + age group (3) [+ interval effects].
Interval effects (sum-to-zero over intervals) for onset/relapse ("risk") and remission separately;
projection uses the average interval (effects = 0).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

AGE_LABELS = ["45–54", "55–64", "65–74", "≥75"]
INTERVALS = ["2011–13", "2013–15", "2015–18", "2018–20", "2020–22"]
NOMINAL_T = {1: 2011.6, 2: 2013.6, 3: 2015.6, 4: 2018.6, 5: 2020.7, 6: 2022.6}


def pmat(a, b, c, t):
    """P(t) for Q=[[-a,a,0],[0,-b,b],[0,c,-c]]; arrays broadcast -> (...,3,3)."""
    s = b + c
    ea, es = np.exp(-a * t), np.exp(-s * t)
    pdd = c / s + b / s * es
    pdr = 1 - pdd
    prd = c / s * (1 - es)
    prr = 1 - prd
    d = a - s
    near = np.abs(d) < 1e-8
    ratio_term = np.where(near, t * es, (es - ea) / np.where(near, 1.0, d))
    pnd = c / s * (1 - ea) + (b / s) * a * ratio_term
    pnn = ea
    pnr = 1 - pnn - pnd
    z = np.zeros_like(pnn)
    P = np.stack([np.stack([pnn, pnd, pnr], -1), np.stack([z, pdd, pdr], -1), np.stack([z, prd, prr], -1)], -2)
    return np.clip(P, 0, 1)


class CTMC:
    def __init__(self, panel, max_slot=6, period=True):
        P = panel[(panel.age >= 45) & panel.sex.notna() & panel.cesd.notna()].copy()
        ids = P.ID.unique()
        self.ids = ids
        n = len(ids)
        idx = pd.Series(np.arange(n), index=ids)
        self.S = max_slot
        obs = -np.ones((n, 6), dtype=int)
        tt = np.tile([NOMINAL_T[s] for s in range(1, 7)], (n, 1)).astype(float)
        r = idx[P.ID].values
        obs[r, P.wave.values - 1] = P.dep.values.astype(int)
        tt[r, P.wave.values - 1] = P.t.values
        # birth year approx from first obs
        first = P.groupby("ID").first()
        by = (first.t - first.age - 0.5).reindex(ids).values
        women = (first.sex.reindex(ids) == "Women").values.astype(float)
        obs[:, max_slot:] = -1
        keep = (obs >= 0).sum(1) >= 2
        self.obs, self.tt, self.by, self.women = obs[keep], tt[keep], by[keep], women[keep]
        self.ids = ids[keep]
        age = self.tt - self.by[:, None]
        ag = np.digitize(age, [55, 65, 75])  # 0..3
        self.ag = ag
        self.dt = np.diff(self.tt, axis=1)
        self.period = period
        self.n_int = max_slot - 1
        self.first = (self.obs >= 0).argmax(1)
        self.names = []
        for tr in ("onset", "remission", "relapse"):
            self.names += [f"{tr}:intercept", f"{tr}:women"] + [f"{tr}:age{AGE_LABELS[k]}" for k in (1, 2, 3)]
        if period:
            self.names += [f"period_risk:{INTERVALS[k]}" for k in range(self.n_int - 1)] + [f"period_remit:{INTERVALS[k]}" for k in range(self.n_int - 1)]
        self.names += [f"piN:{s}:{AGE_LABELS[k]}" for s in ("Men", "Women") for k in range(4)]

    def unpack(self, th):
        th = np.asarray(th)
        B = th[:15].reshape(3, 5)
        j = 15
        if self.period:
            k = self.n_int - 1
            pr = np.append(th[j:j + k], -th[j:j + k].sum()); j += k
            pm = np.append(th[j:j + k], -th[j:j + k].sum()); j += k
        else:
            pr = pm = np.zeros(self.n_int)
        piN = 1 / (1 + np.exp(-th[j:j + 8].reshape(2, 4)))
        return B, pr, pm, piN

    @staticmethod
    def lograte(B, women, ag):
        agd = np.stack([(ag == k).astype(float) for k in (1, 2, 3)], -1)
        return B[0] + B[1] * women + (agd * B[2:]).sum(-1)

    def rates(self, th, women, ag, interval=None):
        B, pr, pm, _ = self.unpack(th)
        a = np.exp(self.lograte(B[0], women, ag) + (pr[interval] if interval is not None else 0))
        b = np.exp(self.lograte(B[1], women, ag) + (pm[interval] if interval is not None else 0))
        c = np.exp(self.lograte(B[2], women, ag) + (pr[interval] if interval is not None else 0))
        return a, b, c

    def negll(self, th):
        _, _, _, piN = self.unpack(th)
        n = len(self.obs)
        alpha = np.zeros((n, 3))
        ll = np.zeros(n)
        started = np.zeros(n, bool)
        for s in range(self.S):
            o = self.obs[:, s]
            e = np.ones((n, 3))
            e[o == 1] = [0, 1, 0]
            e[o == 0] = [1, 0, 1]
            if s > 0:
                a, b, c = self.rates(th, self.women, self.ag[:, s - 1], s - 1)
                Pm = pmat(a, b, c, np.maximum(self.dt[:, s - 1], 0.05))
                alpha = np.einsum("ni,nij->nj", alpha, Pm)
            new = (self.first == s)
            if new.any():
                pin = piN[self.women[new].astype(int), self.ag[new, s]]
                alpha[new] = np.where(self.obs[new, s][:, None] == 1, [0, 1, 0],
                                      np.stack([pin, np.zeros_like(pin), 1 - pin], -1))
                started |= new
                continue_mask = started & ~new
            else:
                continue_mask = started
            alpha[continue_mask] *= e[continue_mask]
            tot = alpha.sum(1)
            ok = started & (tot > 0)
            ll[continue_mask] += np.log(np.maximum(tot[continue_mask], 1e-300))
            alpha[ok] /= tot[ok, None]
        return -ll.sum()

    def start(self):
        th = np.zeros(len(self.names))
        th[[0, 5, 10]] = np.log([0.12, 0.35, 0.25])
        return th

    def fit(self, th0=None):
        from statsmodels.tools.numdiff import approx_hess3
        th0 = self.start() if th0 is None else th0
        r = minimize(self.negll, th0, method="L-BFGS-B", options=dict(maxiter=500))
        r = minimize(self.negll, r.x, method="BFGS", options=dict(maxiter=200, gtol=1e-4))
        self.th = r.x
        self.res = r
        Hs = approx_hess3(self.th, self.negll)
        self.cov = np.linalg.pinv(Hs)
        self.se = np.sqrt(np.clip(np.diag(self.cov), 0, None))
        return self

    def rate_table(self, th=None):
        th = self.th if th is None else th
        rows = []
        for sx, wv in (("Men", 0.0), ("Women", 1.0)):
            for k, lab in enumerate(AGE_LABELS):
                a, b, c = self.rates(th, np.array([wv]), np.array([k]))
                rows.append(dict(sex=sx, ageg=lab, onset=a[0], remission=b[0], relapse=c[0]))
        return pd.DataFrame(rows)

    def draws(self, n, seed=1):
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.th, self.cov, size=n, method="eigh")
