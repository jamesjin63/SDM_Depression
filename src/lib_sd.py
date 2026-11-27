"""System dynamics model of depressive symptoms and services, adults aged >=45 in China.

Cells: sex (Men, Women) x 9 age groups (45–49 ... 80–84, 85+). States per cell (shares, sum 1):
  0 N never-positive | 1 U symptomatic, unrecognised | 2 W recognised, waiting | 3 T acute treatment
  4 R remitted, no care | 5 M post-remission care (consolidation / maintenance)
Population counts are anchored to UN WPP 2024 (medium) by sex and age; the model evolves composition.
Monthly step, competing risks within each source state; vectorised over a leading batch dimension B.

Flows:  N->U onset a*(1-prevention) | U->W detection delta(t)+screening | U,W->R natural remission b
        W->T starts = min(demand, free capacity) | T course ends at 1/dur_T: remitted (p_remT) -> M (p_maint) or R,
        not remitted -> another course (p_cont) or U | M->R at 1/dur_M | R->U relapse c | M->U relapse c*RR_maint
        excess mortality in U,W,T = m_bg*(HR-1) | ageing 1/60 per month | entrants at 45 with fixed composition
Capacity (national, treatment units per month): used = h_T*(T + new starts) + h_M*M; H(t) set at 2023.6 to
(ongoing care + new-start demand)/util,
grows at gH per year; scenario expansions arrive through a third-order (Erlang-3) delay.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from settings import WPP
AGE5 = ["45–49", "50–54", "55–59", "60–64", "65–69", "70–74", "75–79", "80–84", "85+"]
G4 = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
IS65 = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1], bool)
N_, U_, W_, T_, R_, M_ = range(6)
SYM = [U_, W_, T_]
DT = 1 / 12
PERIOD_EDGES = [2013.6, 2015.6, 2018.6, 2020.7]   # interval index 0..4 before 2023.6
HIST_END = 2023.6
STOCK_KEYS = {"pop", "sym", "N", "U", "W", "T", "R", "M", "H", "used", "sym65", "pop65", "sym_g", "pop_g", "Hreq"}
SCEN_DEFAULT = dict(screen65=0.0, screen45=0.0, sens=0.82, sens_step1=0.92, spec=0.67, complete=0.45, cap_mult=0.0, cap_delay=2.0,
                    prev_cov65=0.0, prev_RR=1.0, delta_mult=1.0)


def load_pop(y0=2011, y1=2050):
    out = []
    for y in range(y0, y1 + 1):
        d = pd.read_csv(WPP / f"china_{y}.csv")
        d["lo"] = d.Age.str.extract(r"^(\d+)").astype(int)
        rows = []
        for sx in ("M", "F"):
            rows.append([d.loc[d.lo == 40, sx].sum()] + [d.loc[d.lo == a, sx].sum() for a in range(45, 85, 5)]
                        + [d.loc[d.lo >= 85, sx].sum()])
        out.append(rows)
    return np.array(out, float), np.arange(y0, y1 + 1)


POP, POP_YEARS = load_pop()


def pop_at(t):
    f = np.clip(t - 0.5 - POP_YEARS[0], 0, len(POP_YEARS) - 1.000001)
    i = int(f)
    w = f - i
    return POP[i] * (1 - w) + POP[min(i + 1, len(POP) - 1)] * w


def erlang3_cdf(t, mean):
    x = 3 / np.asarray(mean, float) * max(t, 0.0)
    return 1 - np.exp(-x) * (1 + x + x ** 2 / 2)


def simulate(par, scen=None, t0=2011.6, t1=2041 + 11 / 12, record_from=2011.0, snap_times=(), unlimited=False):
    """Run the model. par: dict of arrays with batch dim B (see 00_run_analysis.build_par).
    scen: dict with start_year, ramp_years and SCEN_DEFAULT keys plus optional p_maint, dur_M (scalars or (B,))."""
    B = par["a"].shape[0]
    sc = dict(SCEN_DEFAULT)
    sc.update(scen or {})
    sy = sc.get("start_year", 9999.0)
    ramp = sc.get("ramp_years", 1.0)
    V = {k: np.broadcast_to(np.asarray(v, float), (B,)).copy() for k, v in sc.items()
         if k not in ("start_year", "ramp_years")}
    pm_target = V.get("p_maint", par["p_maint"])
    dM_target = V.get("dur_M", par["dur_M"])
    x = par["x0"].copy()
    a9, b9, c9 = par["a"][:, :, G4], par["b"][:, :, G4], par["c"][:, :, G4]
    mex = (par["mbg"][:, :, G4] * (par["HR"][:, None, None] - 1)).clip(0)
    is65 = IS65[None, None, :]
    H0 = None
    out, acc, snaps = {"t": [], "T_share": []}, None, {}
    snap_steps = {int(round((st - t0) * 12)): st for st in snap_times}
    for k in range(int(round((t1 - t0) * 12)) + 1):
        t = t0 + k * DT
        P = pop_at(t)
        Pc = P[None, :, 1:]                      # (1,2,9)
        if k in snap_steps:
            snaps[snap_steps[k]] = _snap(x, Pc)
        if t < HIST_END:
            j = int(np.searchsorted(PERIOD_EDGES, t))
            pr = np.exp(par["period_risk"][:, j])[:, None, None]
            pmr = np.exp(par["period_remit"][:, j])[:, None, None]
        else:
            pr = pmr = 1.0
        on = float(np.clip((t - sy) / ramp, 0, 1)) if t >= sy else 0.0
        delta = par["delta0"] * np.exp(par["delta_slope"] * (min(t, HIST_END) - 2011.0))
        delta = delta * (1 + (V["delta_mult"] - 1) * on)
        cov = np.where(is65, (V["screen65"] * on)[:, None, None], (V["screen45"] * on)[:, None, None])
        h_scr = -np.log(1 - np.clip(cov * (V["sens"] * V["complete"])[:, None, None], 0, 0.99))
        h_det = delta[:, None, None] + h_scr
        prev_eff = np.where(is65, (V["prev_cov65"] * (1 - V["prev_RR"]) * on)[:, None, None], 0.0)
        p_maint = par["p_maint"] + (pm_target - par["p_maint"]) * on
        dur_M = par["dur_M"] + (dM_target - par["dur_M"]) * on

        A = a9 * pr * (1 - prev_eff)
        Bm = b9 * pmr
        C = c9 * pr
        pN = 1 - np.exp(-A * DT)
        hU = h_det + Bm
        qU = 1 - np.exp(-hU * DT)
        pUW, pUR = qU * h_det / hU, qU * Bm / hU
        pWR = 1 - np.exp(-Bm * DT)
        pT = 1 - np.exp(-(12 / par["dur_T"]) * DT)[:, None, None]
        pR = 1 - np.exp(-C * DT)
        hM1 = C * par["RR_maint"][:, None, None]
        hM2 = np.broadcast_to((12 / dur_M)[:, None, None], C.shape)
        qM = 1 - np.exp(-(hM1 + hM2) * DT)
        pMU, pMR = qM * hM1 / (hM1 + hM2), qM * hM2 / (hM1 + hM2)

        counts = x * Pc[..., None]
        T_tot, M_tot = counts[..., T_].sum((1, 2)), counts[..., M_].sum((1, 2))
        used = par["h_T"] * T_tot + par["h_M"] * M_tot
        dem_share = (1 - np.exp(-par["rate_start"] * 12 * DT))[:, None, None] * x[..., W_]
        dem_tot = (dem_share * Pc).sum((1, 2))
        if t >= HIST_END and H0 is None:
            H0 = (used + par["h_T"] * dem_tot) / par["util"]   # capacity covers ongoing care + new starts
        if H0 is not None:
            extra = V["cap_mult"] * erlang3_cdf(t - sy, V["cap_delay"]) if t >= sy else 0.0
            H = H0 * (1 + par["gH"]) ** (t - HIST_END) * (1 + extra)
        else:
            H = np.full(B, np.nan)
        if H0 is None or unlimited:
            frac = np.ones(B)
        else:
            free = np.maximum(H - used, 0)
            frac = np.minimum(1, free / par["h_T"] / np.maximum(dem_tot, 1e-9))
        fWT = np.minimum(dem_share * frac[:, None, None], x[..., W_] * (1 - pWR))

        fNU = x[..., N_] * pN
        fUW, fUR = x[..., U_] * pUW, x[..., U_] * pUR
        # half-step correction: people detected during the month keep half a month of natural remission
        fUR = fUR + fUW * pWR / 2
        fUW = fUW * (1 - pWR / 2)
        fWR = x[..., W_] * pWR
        exT = x[..., T_] * pT
        prem = par["p_remT"][:, None, None]
        fTM = exT * prem * p_maint[:, None, None]
        fTR = exT * prem - fTM
        fTU = exT * (1 - prem) * (1 - par["p_cont"][:, None, None])   # non-remitters who stop; the rest continue
        fRU = x[..., R_] * pR
        fMU, fMR = x[..., M_] * pMU, x[..., M_] * pMR
        nx = x.copy()
        nx[..., N_] -= fNU
        nx[..., U_] += fNU - fUW - fUR + fTU + fRU + fMU
        nx[..., W_] += fUW - fWT - fWR
        nx[..., T_] += fWT - exT + exT * (1 - prem) * par["p_cont"][:, None, None]
        nx[..., R_] += fUR + fWR + fTR - fRU + fMR
        nx[..., M_] += fTM - fMU - fMR
        dsh = nx[..., SYM] * (mex * DT)[..., None]
        nx[..., SYM] -= dsh
        exd = (dsh.sum(-1) * Pc).sum((1, 2))
        nx /= nx.sum(-1, keepdims=True)
        stay = np.broadcast_to(Pc * (1 - DT / 5), (B, 2, 9)).copy()
        stay[..., -1] = Pc[..., -1]
        inflow = np.concatenate([np.broadcast_to(P[None, :, :1] * DT / 5, (B, 2, 1)),
                                 np.broadcast_to(Pc[..., :-1] * DT / 5, (B, 2, 8))], -1)
        src = np.concatenate([par["entr"][:, :, None, :], nx[:, :, :-1, :]], 2)
        x = (stay[..., None] * nx + inflow[..., None] * src) / (stay + inflow)[..., None]

        if t >= record_from:
            sym_c = x[..., SYM].sum(-1) * Pc
            elig = (Pc * (1 - x[..., [W_, T_, M_]].sum(-1)))
            scr = (cov * DT * elig).sum((1, 2))
            pU_el = (x[..., U_] * Pc).sum((1, 2)) / np.maximum(elig.sum((1, 2)), 1)
            rec = dict(
                pop=np.broadcast_to(Pc.sum(), (B,)), sym=sym_c.sum((1, 2)),
                N=(x[..., N_] * Pc).sum((1, 2)), U=(x[..., U_] * Pc).sum((1, 2)), W=(x[..., W_] * Pc).sum((1, 2)),
                T=(x[..., T_] * Pc).sum((1, 2)), R=(x[..., R_] * Pc).sum((1, 2)), M=(x[..., M_] * Pc).sum((1, 2)),
                onset=(fNU * Pc).sum((1, 2)), relapse=((fRU + fMU) * Pc).sum((1, 2)), starts=(fWT * Pc).sum((1, 2)),
                detect=(fUW * Pc).sum((1, 2)), screened=scr,
                reviews=scr * (pU_el * V["sens_step1"] + (1 - pU_el) * (1 - V["spec"])),  # step-1 positives go to review
                excess_deaths=exd, H=H, used=used + par["h_T"] * (fWT * Pc).sum((1, 2)), Hreq=used + par["h_T"] * dem_tot,
                maint_pm=M_tot * DT,
                prev_part=(np.where(is65, (V["prev_cov65"] * on)[:, None, None], 0.0) * Pc * DT).sum((1, 2)),
                sym65=sym_c[:, :, IS65].sum((1, 2)), pop65=np.broadcast_to(Pc[..., IS65].sum(), (B,)),
                sym_g=np.stack([sym_c[:, :, G4 == j].sum((1, 2)) for j in range(4)], -1),
                pop_g=np.broadcast_to(np.array([Pc[..., G4 == j].sum() for j in range(4)]), (B, 4)),
            )
            yr = int(np.floor(t + 1e-9))
            if acc is None or acc[0] != yr:
                if acc is not None:
                    _flush(out, acc)
                acc = [yr, {kk: np.zeros(np.shape(v)) for kk, v in rec.items()}, 0]
            for kk, v in rec.items():
                acc[1][kk] = acc[1][kk] + np.asarray(v, float)
            acc[2] += 1
    if acc is not None:
        _flush(out, acc)
    res = {kk: np.array(v) for kk, v in out.items()}
    res["snaps"] = snaps
    return res


def _snap(x, Pc):
    sym_c = x[..., SYM].sum(-1) * Pc
    Pb = np.broadcast_to(Pc, sym_c.shape)
    prev = np.stack([sym_c[:, :, G4 == j].sum(-1) / Pb[:, :, G4 == j].sum(-1) for j in range(4)], -1)
    prev_both = np.stack([sym_c[:, :, G4 == j].sum((1, 2)) / Pb[:, :, G4 == j].sum((1, 2)) for j in range(4)], -1)
    return dict(prev=prev, prev_both=prev_both, prev_all=sym_c.sum((1, 2)) / Pb.sum((1, 2)),
                T_share=(x[..., T_] * Pc).sum((1, 2)) / sym_c.sum((1, 2)), comp=x.copy(), Pc=Pb.copy())


def _flush(out, acc):
    yr, d, n = acc
    out["t"].append(yr)
    for k, v in d.items():
        out.setdefault(k, []).append(v / n if k in STOCK_KEYS else v)
    out["T_share"].append((d["T"] / n) / np.maximum(d["sym"] / n, 1))
