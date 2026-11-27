#!/usr/bin/env python3
"""System dynamics: parameters, cascade calibration, validation, scenarios S0–S7, PSA,
equal-budget allocation, ageing projection to 2050 and falsification tests. Writes work/sim.pkl."""
import itertools
import pickle
import time


import numpy as np
import pandas as pd

import lib_sd as sd
import lib_dist
from lib_ctmc import CTMC
from lib_panel import build_panel

from settings import WORK
NB = 1000
SEED = 20261126
T0 = 2011.5
START = 2027.0
CNY_PER_USD = 7.1875   # 2025 annual average, US Federal Reserve G.5A (FRED AEXCHUS); unit costs entered in CNY, outputs in USD
EVAL = list(range(2027, 2042))           # 2027–2041 inclusive (15 years)

ASSUME = {k: (sp["base"], sp["q025"], sp["q975"], sp["unit"], sp["source"]) for k, sp in lib_dist.DIST_SPECS.items()}
SCEN = {
    "S0": dict(label="Baseline", sc={}),
    "S1": dict(label="Screening", sc=dict(screen65=0.30, screen45=0.10)),
    "S2": dict(label="Capacity +50%", sc=dict(cap_mult=0.50, cap_delay=2.0)),
    "S3": dict(label="Screening + capacity", sc=dict(screen65=0.30, screen45=0.10, cap_mult=0.50, cap_delay=2.0)),
    "S4": dict(label="Relapse prevention", sc=dict(p_maint=0.80, dur_M=24.0)),
    "S5": dict(label="Upstream prevention", sc=dict(prev_cov65=0.30)),
    "S7": dict(label="National targets", sc=dict(cap_mult=4.5 / 3.55 - 1, cap_delay=3.0, delta_mult=1.8)),
}
PSA_SCEN_KEYS = ("sens", "sens_step1", "spec", "complete", "prev_RR")


def tri(rng, base, lo, hi, n):
    if lo == hi:
        return np.full(n, base)
    return rng.triangular(lo, base, hi, n)


def shell(slots):
    o = CTMC.__new__(CTMC)
    o.period, o.n_int = True, slots - 1
    return o


def rates_from_theta(th, slots):
    o = shell(slots)
    women = np.array([[0.0] * 4, [1.0] * 4])
    ag = np.array([[0, 1, 2, 3]] * 2)
    a, b, c = o.rates(th, women, ag)
    _, pr, pm, piN = o.unpack(th)
    pr5, pm5 = np.zeros(5), np.zeros(5)
    pr5[:len(pr)], pm5[:len(pm)] = pr, pm
    return a, b, c, pr5, pm5, piN


def build_par(thetas, slots, assume, est, data0, hr):
    """thetas (B,k); assume dict name->(B,) ; returns par dict for lib_sd."""
    B = len(thetas)
    out = {k: np.zeros((B, 2, 4)) for k in ("a", "b", "c")}
    out["period_risk"], out["period_remit"] = np.zeros((B, 5)), np.zeros((B, 5))
    piN = np.zeros((B, 2, 4))
    for i, th in enumerate(thetas):
        a, b, c, pr, pm, pn = rates_from_theta(th, slots)
        out["a"][i], out["b"][i], out["c"][i] = a, b, c
        out["period_risk"][i], out["period_remit"][i], piN[i] = pr, pm, pn
    for k in ("rate_start", "dur_T", "p_remT", "p_cont", "p_maint", "dur_M", "RR_maint", "h_M", "util", "gH"):
        out[k] = np.asarray(assume[k], float) * np.ones(B)
    out["h_T"] = np.ones(B)
    mr = est["mort_rates"]
    mbg = np.zeros((2, 4))
    for si, sx in enumerate(("Men", "Women")):
        for j, ag in enumerate(["45–54", "55–64", "65–74", "≥75"]):
            mbg[si, j] = mr[(mr.sex == sx) & (mr.ageg == ag) & (mr.dep == 0)].rate.iloc[0]
    out["mbg"] = np.broadcast_to(mbg, (B, 2, 4)).copy()
    out["HR"] = np.asarray(hr, float) * np.ones(B)
    # initial composition and entrants (CHARLS 2011, weighted)
    D, T0f = data0["D"], data0["T_frac"]
    pin9 = piN[:, :, sd.G4]
    x0 = np.zeros((B, 2, 9, 6))
    x0[..., sd.U_] = D * (1 - T0f)
    x0[..., sd.T_] = D * T0f
    x0[..., sd.N_] = (1 - D) * pin9
    x0[..., sd.R_] = (1 - D) * (1 - pin9)
    out["x0"] = x0
    out["entr"] = x0[:, :, 0, :].copy()
    out["delta0"], out["delta_slope"] = np.full(B, 0.045), np.full(B, 0.07)
    return out


def take(par, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] > 1 else v) for k, v in par.items()}


def calibrate_delta(par, targets, times, iters=7):
    """Gauss-Newton on (log delta0, slope) so modelled T/(U+W+T) matches CHARLS treated share among CES-D>=10."""
    B = par["a"].shape[0]
    ld, sl = np.log(par["delta0"]), par["delta_slope"].copy()
    y = np.log(np.asarray(targets))
    h = 1e-3
    for _ in range(iters):
        p3 = {k: (np.concatenate([v, v, v]) if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == B else v)
              for k, v in par.items()}
        p3["delta0"] = np.exp(np.concatenate([ld, ld + h, ld]))
        p3["delta_slope"] = np.concatenate([sl, sl, sl + h])
        r = sd.simulate(p3, t0=T0, t1=max(times) + 0.01, record_from=9999, snap_times=times)
        f = np.log(np.stack([r["snaps"][t]["T_share"] for t in times], -1))  # (3B, m)
        f0, f1, f2 = f[:B], f[B:2 * B], f[2 * B:]
        J = np.stack([(f1 - f0) / h, (f2 - f0) / h], -1)     # (B,m,2)
        res = y[None] - f0
        JTJ = np.einsum("bmi,bmj->bij", J, J) + 1e-9 * np.eye(2)
        step = np.linalg.solve(JTJ, np.einsum("bmi,bm->bi", J, res))
        ld, sl = ld + step[:, 0], sl + step[:, 1]
    par = dict(par)
    par["delta0"], par["delta_slope"] = np.exp(ld), sl
    rmse = np.sqrt((res ** 2).mean(1))
    return par, rmse


BASE_SC = {k: ASSUME[k][0] for k in PSA_SCEN_KEYS}


def run(par, key_sc, extra=None, t1=2041 + 11 / 12, unlimited=False, snap_times=()):
    sc = dict(BASE_SC) if par["a"].shape[0] == 1 else {}
    sc.update(SCEN[key_sc]["sc"] if key_sc else {})
    sc.update(extra or {})
    sc.setdefault("start_year", START)
    sc.setdefault("ramp_years", 1.0)
    return sd.simulate(par, sc, t0=T0, t1=t1, record_from=2011.0, unlimited=unlimited, snap_times=snap_times)


def detect_unit_cost(r1, r0, A):
    """CNY per additional recognition achieved by the S1 screening programme (per draw), 2027–2041."""
    m = np.isin(np.asarray(r1["t"]), EVAL)
    spend = (A["c_screen"] * r1["screened"][m] + A["c_review"] * r1["reviews"][m]).sum(0)
    extra = (r1["detect"][m] - r0["detect"][m]).sum(0)
    return spend / np.maximum(extra, 1e-9)


def annual_cost(r, r0, A, c_detect=None):
    """c_detect: CNY per extra recognition, charged when recognition is raised without an explicit screening
    programme (S7 delta_mult); taken from S1 so that S7 and S3 are costed on the same basis."""
    yrs = np.asarray(r["t"])
    m = np.isin(yrs, EVAL)
    H_extra = np.nan_to_num(r["H"][m] - r0["H"][m])
    cost = (A["c_screen"] * r["screened"][m] + A["c_review"] * r["reviews"][m] + A["c_unit"] * 12 * H_extra
            + A["c_drug"] * 12 * (r["T"][m] - r0["T"][m])
            + A["c_maint"] * 12 * (r["maint_pm"][m] - r0["maint_pm"][m])
            + A["c_prev"] * r["prev_part"][m])
    if c_detect is not None:
        cost = cost + c_detect * np.maximum(r["detect"][m] - r0["detect"][m], 0)
    return cost / CNY_PER_USD  # (years, B) 2025 USD per year


def outcomes(r, r0, A, c_detect=None):
    yrs = np.asarray(r["t"])
    m = np.isin(yrs, EVAL)
    o = dict(
        PY=r["sym"][m].sum(0), PY_averted=(r0["sym"][m] - r["sym"][m]).sum(0),
        PY65_averted=(r0["sym65"][m] - r["sym65"][m]).sum(0),
        relapse_averted=(r0["relapse"][m] - r["relapse"][m]).sum(0),
        onset_averted=(r0["onset"][m] - r["onset"][m]).sum(0),
        starts_extra=(r["starts"][m] - r0["starts"][m]).sum(0),
        deaths_averted=(r0["excess_deaths"][m] - r["excess_deaths"][m]).sum(0),
        W_peak=r["W"][m].max(0), W_2041=r["W"][m][-1], W0_2041=r0["W"][m][-1],
        util_2041=r["used"][m][-1] / r["H"][m][-1],
        Tshare_2041=r["T_share"][m][-1], Tshare0_2041=r0["T_share"][m][-1],
    )
    o["detect_extra"] = (r["detect"][m] - r0["detect"][m]).sum(0)
    cost = annual_cost(r, r0, A, c_detect)
    o["cost_total"] = cost.sum(0)
    o["cost_per_PY"] = np.where(
        o["PY_averted"] > 0,
        o["cost_total"] / o["PY_averted"],
        np.where(o["cost_total"] > 0, np.inf, np.nan),
    )
    return o


def main():
    t_start = time.time()
    est = pickle.load(open(WORK / "est.pkl", "rb"))
    rng = np.random.default_rng(SEED)
    P, _ = build_panel()
    d1 = P[(P.wave == 1) & (P.age >= 45) & P.sex.notna() & P.dep.notna() & (P.w > 0)].copy()
    d1["a5"] = np.minimum((d1.age - 45) // 5, 8).astype(int)
    D = np.zeros((2, 9))
    for si, sx in enumerate(("Men", "Women")):
        for a5 in range(9):
            g = d1[(d1.sex == sx) & (d1.a5 == a5)]
            D[si, a5] = np.average(g.dep, weights=g.w)
    t1 = est["table1"].set_index("wave")
    data0 = dict(D=D, T_frac=t1.loc[1, "rx_p"], n_cells=d1.groupby(["sex", "a5"]).size().to_dict())
    wave_t = {w: round(est["wave_t"][w] * 12) / 12 for w in est["wave_t"]}
    rx_targets = {w: t1.loc[w, "rx_p"] for w in (2, 3, 4, 6)}

    ct = est["ctmc"]["full"]
    G = est["mort_glm"]
    # ---------------- base case (B = 1)
    A0 = {k: v[0] for k, v in ASSUME.items()}
    par_b = build_par(ct["th"][None], 6, A0, est, data0, G["HR"])
    par_b, rmse_b = calibrate_delta(par_b, [rx_targets[w] for w in (2, 3, 4, 6)], [wave_t[w] for w in (2, 3, 4, 6)])
    # ---------------- PSA draws
    th_draws = rng.multivariate_normal(ct["th"], ct["cov"], size=NB, method="eigh")
    A_psa = lib_dist.sample_psa(rng, NB)  # Beta / LogNormal / Gamma / TruncNorm; enforces sens <= sens_step1
    hr = np.exp(rng.normal(np.log(G["HR"]), G["se"]["dep"], NB))
    par_p = build_par(th_draws, 6, A_psa, est, data0, hr)
    par_p, rmse_p = calibrate_delta(par_p, [rx_targets[w] for w in (2, 3, 4, 6)], [wave_t[w] for w in (2, 3, 4, 6)])
    psa_sc = {k: A_psa[k] for k in PSA_SCEN_KEYS}
    print(f"calibrated ({time.time() - t_start:.0f}s); base rmse {rmse_b[0]:.3f}; PSA median rmse {np.median(rmse_p):.3f}")

    snaps = [wave_t[w] for w in range(1, 7)]
    sim = dict(CNY_PER_USD=CNY_PER_USD, ASSUME=ASSUME, SCEN={k: dict(label=v["label"], sc=v["sc"]) for k, v in SCEN.items()}, data0=data0,
               wave_t=wave_t, rx_targets=rx_targets, rmse_b=rmse_b, rmse_p=rmse_p, NB=NB, SEED=SEED, EVAL=EVAL,
               A_psa=A_psa, hr_psa=hr, par_b_delta=(par_b["delta0"], par_b["delta_slope"]),
               par_p_delta=(par_p["delta0"], par_p["delta_slope"]),
               par_p_rates={k: par_p[k] for k in ("a", "b", "c", "period_risk", "period_remit")})

    # ---------------- history fit (full model) and holdout validation
    r_hist_b = sd.simulate(par_b, t0=T0, t1=2023.0, record_from=9999, snap_times=snaps)
    r_hist_p = sd.simulate(par_p, t0=T0, t1=2023.0, record_from=9999, snap_times=snaps)
    sim["hist_b"] = {t: {k: v for k, v in s.items() if k not in ("comp", "Pc")} for t, s in r_hist_b["snaps"].items()}
    sim["hist_p"] = {t: {k: v for k, v in s.items() if k not in ("comp", "Pc")} for t, s in r_hist_p["snaps"].items()}
    ch = est["ctmc"]["holdout"]
    par_h = build_par(ch["th"][None], 4, A0, est, data0, G["HR"])
    par_h, _ = calibrate_delta(par_h, [rx_targets[w] for w in (2, 3, 4)], [wave_t[w] for w in (2, 3, 4)])
    th_h = rng.multivariate_normal(ch["th"], ch["cov"], size=NB, method="eigh")
    par_hp = build_par(th_h, 4, A_psa, est, data0, hr)
    par_hp, _ = calibrate_delta(par_hp, [rx_targets[w] for w in (2, 3, 4)], [wave_t[w] for w in (2, 3, 4)])
    sim["hold_b"] = {t: {k: v for k, v in s.items() if k not in ("comp", "Pc")} for t, s in
                     sd.simulate(par_h, t0=T0, t1=2023.0, record_from=9999, snap_times=snaps)["snaps"].items()}
    sim["hold_p"] = {t: {k: v for k, v in s.items() if k not in ("comp", "Pc")} for t, s in
                     sd.simulate(par_hp, t0=T0, t1=2023.0, record_from=9999, snap_times=snaps)["snaps"].items()}
    rh = sd.simulate(par_hp, t0=T0, t1=2023 + 11 / 12, record_from=2011.0)
    sim["hold_traj"] = dict(t=rh["t"], share=np.percentile(rh["sym"] / rh["pop"], [2.5, 50, 97.5], axis=1),
                            T_share=np.percentile(rh["T_share"], [2.5, 50, 97.5], axis=1))
    print(f"validation done ({time.time() - t_start:.0f}s)")

    # ---------------- scenarios (base + PSA)
    keep = ("t", "sym", "sym65", "W", "T", "M", "U", "R", "N", "H", "used", "Hreq", "starts", "relapse", "onset",
            "detect", "screened", "reviews", "excess_deaths", "maint_pm", "prev_part", "T_share", "pop", "pop65", "sym_g", "pop_g")
    res_b, res_p = {}, {}
    for k in SCEN:
        res_b[k] = run(par_b, k)
        res_p[k] = run(par_p, k, extra=psa_sc)
    cdet_b = detect_unit_cost(res_b["S1"], res_b["S0"], A0)
    cdet_p = detect_unit_cost(res_p["S1"], res_p["S0"], A_psa)
    sim["c_detect_usd"] = dict(base=float(cdet_b[0]) / CNY_PER_USD, psa=np.percentile(cdet_p, [2.5, 50, 97.5]) / CNY_PER_USD)
    out_b = {k: outcomes(res_b[k], res_b["S0"], A0, cdet_b if k == "S7" else None) for k in SCEN if k != "S0"}
    out_p = {k: outcomes(res_p[k], res_p["S0"], A_psa, cdet_p if k == "S7" else None) for k in SCEN if k != "S0"}
    sim["res_b"] = {k: {kk: r[kk] for kk in keep} for k, r in res_b.items()}
    sim["res_p_q"] = {k: {kk: np.percentile(r[kk], [2.5, 50, 97.5], axis=1) for kk in keep if kk not in ("t", "sym_g", "pop_g")}
                      for k, r in res_p.items()}
    for k in res_p:
        sim["res_p_q"][k]["t"] = res_p[k]["t"]
    sim["out_b"], sim["out_p"] = out_b, out_p
    # paired % change vs S0 at 5, 10, 15 years (Lancet-style heatmap) and cumulative PY averted
    yrs = list(np.asarray(res_p["S0"]["t"]))
    PC_KEYS = ("sym", "U", "detect", "W", "T", "M", "relapse", "T_share")
    pct = {}
    for k in SCEN:
        if k == "S0":
            continue
        for key in PC_KEYS:
            for y in (2031, 2036, 2041):
                i = yrs.index(y)
                b0, v = res_p["S0"][key][i], res_p[k][key][i]
                pct[(k, key, y)] = np.nanpercentile(100 * (v - b0) / np.where(b0 == 0, np.nan, b0), [2.5, 50, 97.5])
    sim["pct"] = pct
    m = np.asarray(yrs) >= 2027
    sim["cum_av"] = {k: np.percentile(np.cumsum(res_p["S0"]["sym"][m] - res_p[k]["sym"][m], 0), [2.5, 50, 97.5], axis=1)
                     for k in SCEN if k != "S0"}
    sim["cum_years"] = np.asarray(yrs)[m]
    sim["sym_share_q"] = np.percentile(res_p["S0"]["sym"] / res_p["S0"]["pop"], [2.5, 50, 97.5], axis=1)
    comp = {kk: res_b["S0"][kk][:, 0] / res_b["S0"]["pop"][:, 0] for kk in ("N", "U", "W", "T", "R", "M")}
    sim["comp_b"] = comp
    print(f"scenarios done ({time.time() - t_start:.0f}s)")

    # ---------------- equal-budget comparison
    cost1 = {k: annual_cost(res_b[k], res_b["S0"], A0).mean() for k in ("S1", "S2", "S4", "S5")}
    budget = cost1["S1"]
    lever = {
        "Screening": lambda s: dict(screen65=min(0.30 * s, 1.0), screen45=min(0.10 * s, 1.0)),
        "Capacity": lambda s: dict(cap_mult=0.50 * s, cap_delay=2.0),
        "Relapse prevention": lambda s: dict(p_maint=min(A0["p_maint"] + (0.80 - A0["p_maint"]) * s, 0.95), dur_M=6.0 + 18.0 * min(s, 2.0)),
        "Upstream prevention": lambda s: dict(prev_cov65=min(0.30 * s, 1.0)),
    }
    unit_cost = {"Screening": cost1["S1"], "Capacity": cost1["S2"], "Relapse prevention": cost1["S4"], "Upstream prevention": cost1["S5"]}
    names = list(lever)
    combos = [c for c in itertools.product(range(5), repeat=4) if sum(c) == 4]
    alloc = []
    for c in combos:
        ex = {}
        for nm, q in zip(names, c):
            if q:
                ex.update(lever[nm](q / 4 * budget / unit_cost[nm]))
        r = run(par_b, None, extra=ex)
        o = outcomes(r, res_b["S0"], A0)
        alloc.append(dict(**{nm: q * 25 for nm, q in zip(names, c)}, PY_averted=o["PY_averted"][0],
                          relapse_averted=o["relapse_averted"][0], cost_annual=o["cost_total"][0] / len(EVAL),
                          W_2041=o["W_2041"][0]))
    sim["alloc"] = pd.DataFrame(alloc)
    sim["budget"] = budget
    sim["unit_cost"] = unit_cost
    # PSA at equal budget: four single levers and the best mixed allocation
    best = sim["alloc"].sort_values("PY_averted", ascending=False)
    best_mix = best[(best[names] > 0).sum(1) > 1].iloc[0]
    eq_p = {}
    for nm in names:
        r = run(par_p, None, extra={**psa_sc, **lever[nm](budget / unit_cost[nm])})
        eq_p[nm] = outcomes(r, res_p["S0"], A_psa)
    ex = {}
    for nm in names:
        if best_mix[nm] > 0:
            ex.update(lever[nm](best_mix[nm] / 100 * budget / unit_cost[nm]))
    eq_p["Best mix"] = outcomes(run(par_p, None, extra={**psa_sc, **ex}), res_p["S0"], A_psa)
    sim["eq_p"] = eq_p
    sim["best_mix"] = best_mix.to_dict()
    print(f"budget done ({time.time() - t_start:.0f}s)")

    # ---------------- ageing projection to 2050 (S0) and capacity requirement
    sn = (2025.5, 2035.5, 2050.5)
    pr_b = run(par_b, "S0", t1=2050 + 11 / 12, snap_times=sn)
    pr_p = run(par_p, "S0", extra=psa_sc, t1=2050 + 11 / 12, snap_times=sn)
    s7_b = run(par_b, "S7", t1=2050 + 11 / 12)
    sim["proj_b"] = {kk: pr_b[kk] for kk in keep}
    sim["proj_p_q"] = {kk: np.percentile(pr_p[kk], [2.5, 50, 97.5], axis=-1 if pr_p[kk].ndim == 2 else 1)
                       for kk in ("sym", "sym65", "W", "H", "Hreq", "T_share", "used")}
    sim["proj_p_q"]["t"] = pr_p["t"]
    sim["proj_p_symg_q"] = np.percentile(pr_p["sym_g"], [2.5, 50, 97.5], axis=1)
    sim["proj_s7_b"] = {kk: s7_b[kk] for kk in ("t", "H", "Hreq", "T_share", "sym", "W")}

    def shapley(sa, sb):
        """3-factor Shapley decomposition of change in symptomatic count: size, age-sex structure, prevalence."""
        out = []
        for i in range(sa["comp"].shape[0]):
            Pa, Pb = sa["Pc"][i], sb["Pc"][i]
            pa = sa["comp"][i][..., sd.SYM].sum(-1)
            pb = sb["comp"][i][..., sd.SYM].sum(-1)
            Na, Nb = Pa.sum(), Pb.sum()
            fa, fb = (Na, Pa / Na, pa), (Nb, Pb / Nb, pb)
            f = lambda z: z[0] * (z[1] * z[2]).sum()
            phi = np.zeros(3)
            for perm in itertools.permutations(range(3)):
                cur = list(fa)
                for j in perm:
                    before = f(cur)
                    cur[j] = fb[j]
                    phi[j] += f(cur) - before
            out.append(np.append(phi / 6, [f(fa), f(fb)]))
        return np.array(out)  # (B, 5): size, structure, prevalence, S_a, S_b
    sim["decomp_b"] = {f"{a}->{b}": shapley(pr_b["snaps"][a], pr_b["snaps"][b]) for a, b in ((2025.5, 2035.5), (2025.5, 2050.5))}
    sim["decomp_p"] = {f"{a}->{b}": shapley(pr_p["snaps"][a], pr_p["snaps"][b]) for a, b in ((2025.5, 2035.5), (2025.5, 2050.5))}

    def shapley65(sa, sb):
        res = []
        for i in range(sa["comp"].shape[0]):
            m = sd.IS65
            Pa, Pb = sa["Pc"][i][:, m], sb["Pc"][i][:, m]
            pa, pb = sa["comp"][i][:, m][..., sd.SYM].sum(-1), sb["comp"][i][:, m][..., sd.SYM].sum(-1)
            Na, Nb = Pa.sum(), Pb.sum()
            fa, fb = (Na, Pa / Na, pa), (Nb, Pb / Nb, pb)
            f = lambda z: z[0] * (z[1] * z[2]).sum()
            phi = np.zeros(3)
            for perm in itertools.permutations(range(3)):
                cur = list(fa)
                for j in perm:
                    before = f(cur)
                    cur[j] = fb[j]
                    phi[j] += f(cur) - before
            res.append(np.append(phi / 6, [f(fa), f(fb)]))
        return np.array(res)
    sim["decomp65_b"] = {f"{a}->{b}": shapley65(pr_b["snaps"][a], pr_b["snaps"][b]) for a, b in ((2025.5, 2035.5), (2025.5, 2050.5))}
    sim["decomp65_p"] = {f"{a}->{b}": shapley65(pr_p["snaps"][a], pr_p["snaps"][b]) for a, b in ((2025.5, 2035.5), (2025.5, 2050.5))}
    print(f"projection done ({time.time() - t_start:.0f}s)")

    # ---------------- falsification / sensitivity (base case, deterministic)
    def variant(label, par=None, A=None, extra=None):
        par = par or par_b
        A = A or A0
        rr = {k: run(par, k, extra=extra) for k in ("S0", "S1", "S2", "S3", "S4", "S5")}
        o = {k: outcomes(rr[k], rr["S0"], A)["PY_averted"][0] for k in ("S1", "S2", "S3", "S4", "S5")}
        i2041 = list(rr["S0"]["t"]).index(2041)
        o["W0_2041"] = rr["S0"]["W"][i2041][0]
        o["util0_2041"] = (rr["S0"]["used"][i2041] / rr["S0"]["H"][i2041])[0]
        return dict(variant=label, **o)
    sens = [variant("Base case")]
    p2 = dict(par_b); p2["c"] = par_b["a"].copy()
    p2, _ = calibrate_delta(p2, [rx_targets[w] for w in (2, 3, 4, 6)], [wave_t[w] for w in (2, 3, 4, 6)])
    sens.append(variant("No history: relapse rate = first-onset rate", p2))
    for u in (0.60, 0.98):
        p3 = dict(par_b); p3["util"] = np.array([u])
        sens.append(variant(f"Capacity utilisation in 2023 = {u:.2f}", p3))
    for g in (0.0, 0.04):
        p3 = dict(par_b); p3["gH"] = np.array([g])
        sens.append(variant(f"Capacity growth = {g:.0%}/yr", p3))
    p3 = dict(par_b); p3["p_remT"] = np.array([0.35])
    sens.append(variant("Remission in treatment = 0.35", p3))
    p3 = dict(par_b); p3["RR_maint"] = np.array([0.70])
    sens.append(variant("Relapse RR in maintenance = 0.70", p3))
    p3 = dict(par_b); p3["h_M"] = np.array([0.0])
    sens.append(variant("Post-remission care outside treatment capacity (h_M = 0)", p3))
    p3 = dict(par_b); p3["HR"] = np.array([1.0])
    sens.append(variant("No excess mortality (HR = 1)", p3))
    p3 = dict(par_b)
    for k in ("a", "c"):
        p3[k] = par_b[k] * np.exp(par_b["period_risk"][:, 4])[:, None, None]
    p3["b"] = par_b["b"] * np.exp(par_b["period_remit"][:, 4])[:, None, None]
    sens.append(variant("Projection rates of 2020–22 interval", p3))
    sens.append(variant("Screening completion 0.30", extra=dict(complete=0.30)))
    sim["sens"] = pd.DataFrame(sens)
    print(f"sensitivity done ({time.time() - t_start:.0f}s)")

    pickle.dump(sim, open(WORK / "sim.pkl", "wb"))
    print(f"Simulation completed in {time.time() - t_start:.0f}s")
    return sim


if __name__ == "__main__":
    main()
