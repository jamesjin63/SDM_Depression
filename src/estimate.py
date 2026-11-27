#!/usr/bin/env python3
"""Estimation from CHARLS: descriptives, cascade, observed transitions, mortality, CTMC (full + holdout).
Writes work/est.pkl."""
import pickle
import time


import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from lib_ctmc import CTMC, INTERVALS
from lib_panel import AGE_LABELS, WAVE_LABEL, build_panel

from settings import WORK


def wprop(d, y):
    """Weighted proportion with community-clustered linearised 95% CI."""
    d = d[(d.w > 0) & d[y].notna()]
    W = d.w.sum()
    p = (d.w * d[y]).sum() / W
    z = (d.w * (d[y] - p) / W).groupby(d.cluster).sum()
    nc = len(z)
    se = np.sqrt(nc / (nc - 1) * (z ** 2).sum())
    return dict(p=p, lo=max(p - 1.96 * se, 0), hi=p + 1.96 * se, se=se, n=len(d))


def main(force_ctmc=False):
    t_start = time.time()
    P, audit = build_panel()
    A = P[(P.age >= 45) & P.sex.notna() & P.dep.notna()].copy()
    A["cluster"] = A.ID.str[:7]
    A["dep20"] = (A.cesd >= 20).astype(float)
    est = dict(audit=audit, n_panel=len(P))
    est["sample_flow"] = dict(
        rows_all=len(P), rows_age45=int((P.age >= 45).sum()), rows_cesd=int(P.cesd.notna().sum()),
        rows_analysis=len(A), persons_analysis=A.ID.nunique(),
        cesd_missing_share_age45=float(P.loc[P.age >= 45, "cesd"].isna().mean()))
    # missingness comparison (CES-D missing vs observed, age 45+)
    Q = P[P.age >= 45]
    est["missing_cmp"] = Q.assign(miss=Q.cesd.isna()).groupby("miss").agg(
        n=("ID", "size"), age=("age", "mean"), women=("sex", lambda s: (s == "Women").mean()),
        died_next=("died_next", "mean")).reset_index()

    # ---------- Table 1 descriptives by wave
    t1 = []
    for w in range(1, 7):
        d = A[A.wave == w]
        dep = d[d.dep == 1]
        row = dict(wave=w, n=len(d), age_mean=d.age.mean(), age_sd=d.age.std(), women=(d.sex == "Women").mean(),
                   rural=d.rural.mean(), cesd_mean=d.cesd.mean(), cesd_sd=d.cesd.std(), weighted_n=int((d.w > 0).sum()))
        for k, y in (("dep", "dep"), ("dep20", "dep20")):
            r = wprop(d, y)
            row.update({f"{k}_p": r["p"], f"{k}_lo": r["lo"], f"{k}_hi": r["hi"]})
        for k in ("dx", "rx"):
            if dep[k].notna().sum() > 0:
                r = wprop(dep, k)
                row.update({f"{k}_p": r["p"], f"{k}_lo": r["lo"], f"{k}_hi": r["hi"], f"{k}_n": r["n"]})
            else:
                row.update({f"{k}_p": np.nan, f"{k}_lo": np.nan, f"{k}_hi": np.nan, f"{k}_n": 0})
        row["t_mean"] = d.t.mean()
        t1.append(row)
    est["table1"] = pd.DataFrame(t1)

    # ---------- weighted prevalence by wave x sex x age group (calibration targets)
    rows = []
    for w in range(1, 7):
        for sx in ("Both", "Men", "Women"):
            for ag in AGE_LABELS + ["All ≥45"]:
                d = A[A.wave == w]
                if sx != "Both":
                    d = d[d.sex == sx]
                if ag != "All ≥45":
                    d = d[d.ageg == ag]
                r = wprop(d, "dep")
                rows.append(dict(wave=w, sex=sx, ageg=ag, **r))
    est["prev"] = pd.DataFrame(rows)
    est["wave_t"] = A.groupby("wave").t.mean().to_dict()

    # ---------- CES-D distribution (supp)
    est["cesd_dist"] = A.groupby(["wave", A.cesd.round().clip(0, 30)]).size().rename("n").reset_index()

    # ---------- observed adjacent-wave transitions
    tr = []
    for w in range(1, 6):
        m = A[A.wave == w][["ID", "dep", "sex", "ageg", "t"]].merge(
            A[A.wave == w + 1][["ID", "dep", "t"]], on="ID", suffixes=("0", "1"))
        for sx in ("Both", "Men", "Women"):
            mm = m if sx == "Both" else m[m.sex == sx]
            for ag in ["All ≥45"] + AGE_LABELS:
                g = mm if ag == "All ≥45" else mm[mm.ageg == ag]
                s0, s1 = g[g.dep0 == 0], g[g.dep0 == 1]
                tr.append(dict(interval=INTERVALS[w - 1], sex=sx, ageg=ag, n_pairs=len(g), years=(g.t1 - g.t0).mean(),
                               n_neg0=len(s0), onset=s0.dep1.mean(), n_pos0=len(s1), persist=s1.dep1.mean(),
                               recover=1 - s1.dep1.mean()))
    est["obs_trans"] = pd.DataFrame(tr)

    # ---------- first positive vs re-positive (complete histories)
    seq = A.pivot_table(index="ID", columns="wave", values="dep")
    fr = []
    for i in range(2, 6):
        prev_w, cur = list(range(1, i + 1)), i + 1
        ok = seq[prev_w + [cur]].notna().all(1)
        s = seq[ok]
        hist, last = s[prev_w].max(1), s[i]
        nv = s[hist == 0][cur]
        rm = s[(hist == 1) & (last == 0)][cur]
        fr.append(dict(wave=cur, label=WAVE_LABEL[cur], n_complete=int(ok.sum()), n_never=len(nv), p_never=nv.mean(),
                       n_remitted=len(rm), p_remitted=rm.mean(), ratio=rm.mean() / nv.mean()))
    est["first_vs_recur"] = pd.DataFrame(fr)

    # ---------- cascade by subgroup at W6 (weighted)
    d6 = A[(A.wave == 6) & (A.dep == 1)]
    cas = []
    groups = [("All", d6)] + [(f"Sex: {s}", d6[d6.sex == s]) for s in ("Men", "Women")] + \
             [(f"Age: {a}", d6[d6.ageg == a]) for a in AGE_LABELS] + \
             [("Residence: Rural", d6[d6.rural == 1]), ("Residence: Urban", d6[d6.rural == 0])]
    for lab, g in groups:
        rdx, rrx = wprop(g, "dx"), wprop(g, "rx")
        cas.append(dict(group=lab, n=len(g), dx=rdx["p"], dx_lo=rdx["lo"], dx_hi=rdx["hi"],
                        rx=rrx["p"], rx_lo=rrx["lo"], rx_hi=rrx["hi"]))
    est["cascade_w6"] = pd.DataFrame(cas)
    # help-seeking attitude W6 (1 = sick, needs doctor; 2 = cheer up; 997 DK)
    h = A[(A.wave == 6) & A.help_attitude.notna()].copy()
    h["att"] = h.help_attitude.map({1: "Illness — see a doctor", 2: "Not illness — cheer up", 997: "Don't know"})
    att = []
    for dv, lab in ((0, "CES-D <10"), (1, "CES-D ≥10")):
        g = h[h.dep == dv]
        for a in ("Illness — see a doctor", "Not illness — cheer up", "Don't know"):
            g2 = g.assign(y=(g.att == a).astype(float))
            r = wprop(g2, "y")
            att.append(dict(group=lab, attitude=a, p=r["p"], lo=r["lo"], hi=r["hi"], n=r["n"]))
    est["attitude"] = pd.DataFrame(att)

    # ---------- mortality (Poisson, waves 1–5 -> next wave)
    nom = {1: 2.0, 2: 2.0, 3: 3.0, 4: 2.0, 5: 2.0}
    d = A[A.died_next.notna() & (A.wave <= 5)].copy()
    d["expo"] = d.wave.map(nom)
    d["female"] = (d.sex == "Women").astype(int)
    g = smf.glm("died_next ~ dep + C(ageg) + female", data=d, family=sm.families.Poisson(),
                offset=np.log(d.expo)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.ID)[0]})
    est["mort_glm"] = dict(coef=g.params.to_dict(), se=g.bse.to_dict(), n=len(d), deaths=int(d.died_next.sum()),
                           HR=float(np.exp(g.params["dep"])), HR_lo=float(np.exp(g.conf_int().loc["dep", 0])),
                           HR_hi=float(np.exp(g.conf_int().loc["dep", 1])))
    mr = d.groupby(["sex", "ageg", "dep"]).apply(lambda x: pd.Series(dict(deaths=x.died_next.sum(), py=x.expo.sum()))).reset_index()
    mr["rate"] = mr.deaths / mr.py
    est["mort_rates"] = mr

    # ---------- CTMC
    ck = WORK / "ctmc.pkl"
    if ck.exists() and not force_ctmc:
        est["ctmc"] = pickle.load(open(ck, "rb"))
    else:
        out = {}
        for key, slots in (("full", 6), ("holdout", 4)):
            m = CTMC(P, max_slot=slots).fit()
            out[key] = dict(th=m.th, cov=m.cov, se=m.se, names=m.names, negll=float(m.res.fun), success=bool(m.res.success),
                            message=str(m.res.message), n_persons=len(m.obs), n_obs=int((m.obs >= 0).sum()),
                            n_trans=int(((m.obs[:, 1:] >= 0) & (np.maximum.accumulate(m.obs >= 0, 1)[:, :-1])).sum()),
                            rate_table=m.rate_table(), max_slot=slots)
            # gradient norm at optimum (finite differences)
            eps = 1e-5
            f0 = m.negll(m.th)
            grad = np.array([(m.negll(m.th + eps * np.eye(len(m.th))[i]) - f0) / eps for i in range(len(m.th))])
            out[key]["grad_max"] = float(np.abs(grad).max())
            # no-period model for likelihood-ratio check (full only)
            if key == "full":
                m0 = CTMC(P, max_slot=6, period=False)
                th0 = np.concatenate([m.th[:15], m.th[-8:]])
                m0.fit(th0)
                out["noperiod"] = dict(th=m0.th, negll=float(m0.res.fun), names=m0.names, rate_table=m0.rate_table())
        pickle.dump(out, open(ck, "wb"))
        est["ctmc"] = out
    pickle.dump(est, open(WORK / "est.pkl", "wb"))
    print(f"Estimation completed in {time.time() - t_start:.0f}s")
    return est


if __name__ == "__main__":
    import sys
    main(force_ctmc="--refit" in sys.argv)
