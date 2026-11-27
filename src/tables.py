"""Summarise fitted models, calibration and scenario comparisons."""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from lib_ctmc import CTMC
from lib_panel import AGE_LABELS, WAVE_LABEL
import lib_dist
import lib_econ as econ
from settings import WORK, TAB_MAIN, TAB_S

est = pickle.load(open(WORK / "est.pkl", "rb"))
sim = pickle.load(open(WORK / "sim.pkl", "rb"))

SC_LAB = {k: v["label"] for k, v in sim["SCEN"].items()}

def _nz(x, k=1):
    return 0.0 if abs(round(float(x), k)) == 0 else float(x)


def pct(x, k=1):
    return f"{_nz(100 * x, k):.{k}f}"


def q(a, k=1, scale=1.0):
    a = np.asarray(a) / scale
    lo, md, hi = (_nz(v, k) for v in np.nanpercentile(a, [2.5, 50, 97.5]))
    return f"{md:,.{k}f} ({lo:,.{k}f} to {hi:,.{k}f})".replace("-", "−")



def fmt(x, k=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{_nz(x, k):,.{k}f}".replace("-", "−")


T1 = est["table1"].set_index("wave")
PREV = est["prev"]
CT = est["ctmc"]["full"]
OP = sim["out_p"]
MIL = 1e6

OT = est["obs_trans"]
# CIs for CTMC rates by simulation from MVN
rng = np.random.default_rng(7)
sh = CTMC.__new__(CTMC); sh.period, sh.n_int = True, 5
dr = rng.multivariate_normal(CT["th"], CT["cov"], size=4000, method="eigh")
women = np.array([[0.0] * 4, [1.0] * 4]); agg = np.array([[0, 1, 2, 3]] * 2)
RD = np.array([np.stack(sh.rates(t, women, agg)) for t in dr])     # (4000,3,2,4)
RP = np.stack(sh.rates(CT["th"], women, agg))
rate_rows = []
for i, tr in enumerate(("onset", "remission", "relapse")):
    for si, sx in enumerate(("Men", "Women")):
        for j, ag in enumerate(AGE_LABELS):
            lo, hi = np.percentile(RD[:, i, si, j], [2.5, 97.5])
            rate_rows.append(dict(transition=tr, sex=sx, ageg=ag, rate=RP[i, si, j], lo=lo, hi=hi))
RATES = pd.DataFrame(rate_rows)

CAS = est["cascade_w6"]
ATT = est["attitude"]

HB, HP, HOB, HOP = sim["hist_b"], sim["hist_p"], sim["hold_b"], sim["hold_p"]
times = sorted(HB)

calrows = []
for si, sx in enumerate(("Men", "Women")):
    for j, ag in enumerate(AGE_LABELS):

        d = PREV[(PREV.sex == sx) & (PREV.ageg == ag)].sort_values("wave")

        for w, t in zip(range(1, 7), times):
            calrows.append(dict(sex=sx, ageg=ag, wave=w, observed=d.set_index("wave").p.get(w), obs_lo=d.set_index("wave").lo.get(w),
                                obs_hi=d.set_index("wave").hi.get(w), model=HB[t]["prev"][0, si, j],
                                model_lo=np.percentile(HP[t]["prev"][:, si, j], 2.5), model_hi=np.percentile(HP[t]["prev"][:, si, j], 97.5),
                                holdout=HOB[t]["prev"][0, si, j], holdout_lo=np.percentile(HOP[t]["prev"][:, si, j], 2.5),
                                holdout_hi=np.percentile(HOP[t]["prev"][:, si, j], 97.5)))

CAL = pd.DataFrame(calrows)
CAL["err_model"] = CAL.model - CAL.observed
CAL["err_holdout"] = CAL.holdout - CAL.observed
CAL["in_obs_ci_model"] = (CAL.model >= CAL.obs_lo) & (CAL.model <= CAL.obs_hi)
CAL["in_obs_ci_holdout"] = (CAL.holdout >= CAL.obs_lo) & (CAL.holdout <= CAL.obs_hi)

order = ["S1", "S2", "S3", "S4", "S5", "S7"]

EQ = sim["eq_p"]
levers = ["Screening", "Capacity", "Relapse prevention", "Upstream prevention", "Best mix"]
mat5 = np.stack([EQ[k]["PY_averted"] for k in levers], 1)
pbest5 = {k: (mat5.argmax(1) == i).mean() for i, k in enumerate(levers)}
AL = sim["alloc"].sort_values("PY_averted", ascending=False).reset_index(drop=True)
SENS = sim["sens"]
# PRCC
A_psa = sim["A_psa"]
inputs = {k: A_psa[k] for k in ("p_remT", "p_cont", "p_maint", "RR_maint", "dur_T", "dur_M", "rate_start", "util", "gH", "h_M",
                                 "sens", "spec", "complete", "prev_RR")}
pr = sim["par_p_rates"]
inputs["onset rate (mean)"] = pr["a"].mean((1, 2))
inputs["remission rate (mean)"] = pr["b"].mean((1, 2))
inputs["relapse rate (mean)"] = pr["c"].mean((1, 2))
inputs["mortality HR"] = sim["hr_psa"]


def prcc(X, y):
    R = np.column_stack([rankdata(c) for c in X.T])
    ry = rankdata(y)
    out = []
    for j in range(R.shape[1]):
        Z = np.column_stack([np.ones(len(ry)), np.delete(R, j, 1)])
        e1 = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        e2 = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        out.append(np.corrcoef(e1, e2)[0, 1])
    return np.array(out)


X = np.column_stack(list(inputs.values()))
PR = pd.DataFrame({"parameter": list(inputs)})
for k in ("S1", "S2", "S3", "S4", "S5"):
    PR[k] = prcc(X, OP[k]["PY_averted"])
PR["max_abs"] = PR[["S1", "S2", "S3", "S4", "S5"]].abs().max(1)
PR = PR.sort_values("max_abs", ascending=False).reset_index(drop=True)

PB, PQ = sim["proj_b"], sim["proj_p_q"]

def to_md(df, path, title, note):
    d = df.copy().fillna("—").astype(str)
    lines = [f"# {title}", "", note, "", "| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(r) + " |" for r in d.values]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ci(p, lo, hi, k=1):
    return "—" if pd.isna(p) else f"{100 * p:.{k}f} ({100 * lo:.{k}f} to {100 * hi:.{k}f})"


# Table 1
cols = [WAVE_LABEL[w] for w in range(1, 7)]
t1rows = [
    ("Respondents aged ≥45 with CES-D-10, n", [f"{int(T1.loc[w, 'n']):,}" for w in range(1, 7)]),
    ("Age, mean (SD), years", [f"{T1.loc[w, 'age_mean']:.1f} ({T1.loc[w, 'age_sd']:.1f})" for w in range(1, 7)]),
    ("Women, %", [pct(T1.loc[w, "women"]) for w in range(1, 7)]),
    ("Rural residence, %", [pct(T1.loc[w, "rural"]) for w in range(1, 7)]),
    ("CES-D-10 score, mean (SD)", [f"{T1.loc[w, 'cesd_mean']:.2f} ({T1.loc[w, 'cesd_sd']:.2f})" for w in range(1, 7)]),
    ("CES-D-10 ≥10, weighted % (95% CI)", [ci(T1.loc[w, "dep_p"], T1.loc[w, "dep_lo"], T1.loc[w, "dep_hi"]) for w in range(1, 7)]),
    ("CES-D-10 ≥20, weighted % (95% CI)", [ci(T1.loc[w, "dep20_p"], T1.loc[w, "dep20_lo"], T1.loc[w, "dep20_hi"]) for w in range(1, 7)]),
    ("Ever diagnosed with emotional/psychiatric problem, among CES-D ≥10, weighted % (95% CI)",
     [ci(T1.loc[w, "dx_p"], T1.loc[w, "dx_lo"], T1.loc[w, "dx_hi"]) for w in range(1, 7)]),
    ("Currently treated for emotional/psychiatric problem, among CES-D ≥10, weighted % (95% CI)",
     [ci(T1.loc[w, "rx_p"], T1.loc[w, "rx_lo"], T1.loc[w, "rx_hi"]) for w in range(1, 7)]),
]
table1 = pd.DataFrame([dict(Characteristic=a, **dict(zip(cols, b))) for a, b in t1rows])
# Table 2
nm = CT["names"]
th, se = CT["th"], CT["se"]
t2 = []
for tr in ("onset", "remission", "relapse"):
    for sx in ("Men", "Women"):
        for ag in AGE_LABELS:
            r = RATES[(RATES.transition == tr) & (RATES.sex == sx) & (RATES.ageg == ag)].iloc[0]
            t2.append({"Transition": {"onset": "First onset (N→D)", "remission": "Remission (D→R)", "relapse": "Relapse (R→D)"}[tr],
                       "Sex": sx, "Age (years)": ag,
                       "Rate per 100 person-years (95% CI)": f"{100 * r.rate:.1f} ({100 * r.lo:.1f} to {100 * r.hi:.1f})",
                       "Mean time to event (years)": f"{1 / r.rate:.1f}"})
table2 = pd.DataFrame(t2)
# Table 3
t3 = []
for k in order:
    o = OP[k]
    t3.append({"Scenario": f"{k} {SC_LAB[k]}",
               "Person-years averted, millions (95% UI)": q(o["PY_averted"], 1, MIL),
               "% of baseline person-years": q(100 * o["PY_averted"] / (o["PY"] + o["PY_averted"]), 2),
               "Relapses averted, millions (95% UI)": q(o["relapse_averted"], 2, MIL),
               "Extra treatment starts, millions (95% UI)": q(o["starts_extra"], 1, MIL),
               "Waiting in 2041, millions (95% UI)": q(o["W_2041"], 1, MIL),
               "Incremental cost, US$ billion (95% UI)": q(o["cost_total"], 1, 1e9),
               "Cost per person-year averted, US$ (ICER)": econ.fmt_icer(o),
               "Probability cost-effective at US$ 1,000 / 3,000 / 15,000 per PY": econ.fmt_pce(o)})
table3 = pd.DataFrame(t3)
MAIN_TABLES = {
    "Table1_sample_characteristics_by_wave": (table1, "Table 1 | Characteristics of CHARLS respondents aged 45 years or older, depressive symptoms and care, 2011–2023",
        "Unweighted counts, means and percentages; prevalence and care measures use CHARLS individual cross-sectional weights with "
        "95% confidence intervals linearised for clustering by community. CES-D-10, 10-item Center for Epidemiologic Studies "
        "Depression Scale (0–30). Diagnosis is self-reported ever diagnosis of an emotional, nervous or psychiatric problem; "
        "treatment is current treatment for such a problem. Current treatment was not asked in 2020 (—). 2021–23 is wave 6, "
        "fielded over three years, one record per person."),
    "Table2_transition_rates_CTMC": (table2, "Table 2 | Rates of first onset, remission and relapse of depressive symptoms, continuous-time multistate model, CHARLS 2011–2023",
        f"Three-state continuous-time Markov model (N, never CES-D ≥10; D, CES-D ≥10; R, CES-D <10 after an earlier positive) "
        f"fitted by maximum likelihood to {CT['n_persons']:,} people with {CT['n_obs']:,} observations; a person's prior history "
        "at first interview is treated as unknown (hidden N or R). Rates are averages over five wave intervals (sum-to-zero "
        "interval effects); 95% CI from 4,000 draws of the parameter covariance. Mean time to event = 1/rate."),
    "Table3_scenario_outcomes_2027_2041": (table3, "Table 3 | Projected health and service outcomes of policy scenarios compared with baseline, China, aged ≥45 years, 2027–2041",
        f"Medians and 95% uncertainty intervals (UI) from {sim['NB']:,} probabilistic sensitivity draws; all scenarios share draws "
        "(paired comparison). Person-years are years lived with CES-D-10 ≥10 among people aged ≥45 years (population "
        "anchored to UN WPP 2024 medium variant). Costs are incremental programme costs in 2025 US$ (converted from CNY at 7.1875 CNY per US$, "
        "2025 annual average), undiscounted, from the provider perspective; unit costs in Supplementary Table 2. Cost per person-year averted is the incremental "
        "cost-effectiveness ratio (ICER), mean incremental cost divided by mean person-years averted across the paired draws; "
        "Dominated, mean person-years averted ≤0 at positive cost (S4, because post-remission care uses treatment staff time). "
        "Probability cost-effective is the share of draws with positive net monetary benefit (λ × person-years averted − cost > 0) "
        "at λ = US$ 1,000, 3,000 and 15,000 (≈1× GDP per capita) per person-year averted. S7 raises recognition by 80% without a "
        "named programme; its extra recognitions are costed at the per-recognition cost of the S1 screening programme "
        f"(US$ {sim['c_detect_usd']['base']:,.0f} in the base case), so S3 and S7 are costed on the same basis. "
        "Scenarios start in 2027 with a one-year ramp-up."),
}
for name, (df, title, note) in MAIN_TABLES.items():
    df.to_csv(TAB_MAIN / f"{name}.csv", index=False, encoding="utf-8-sig")
    to_md(df, TAB_MAIN / f"{name}.md", title, note)
pd.DataFrame([{"file": k, "title": v[1], "note": v[2]} for k, v in MAIN_TABLES.items()]).to_csv(
    TAB_MAIN / "table_titles_notes.csv", index=False, encoding="utf-8-sig")

# Supplementary tables (publication-formatted; no raw unrounded floats)
def _fnum(v):
    if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, float, np.floating)):
        fv = float(v)
        if fv == int(fv) and abs(fv) >= 10:
            return f"{int(fv):,}"
        return f"{fv:.3g}" if abs(fv) < 1 else f"{fv:.2f}".rstrip("0").rstrip(".")
    return str(v)


PARAM_DESC = {
    "rate_start": "rate_start — treatment initiation rate when capacity free",
    "dur_T": "dur_T — acute treatment course duration",
    "p_remT": "p_remT — remission probability per acute course",
    "p_cont": "p_cont — probability non-remitters continue treatment",
    "p_maint": "p_maint — baseline entry share into post-remission care",
    "dur_M": "dur_M — baseline post-remission care duration",
    "RR_maint": "RR_maint — relapse rate ratio during post-remission care",
    "h_M": "h_M — staff time in post-remission care vs acute treatment",
    "util": "util — baseline treatment capacity utilisation in 2023",
    "gH": "gH — annual baseline growth of treatment capacity",
    "sens": "sens — sensitivity of two-step screening (step 1 → step 2)",
    "sens_step1": "sens_step1 — sensitivity of initial screen (PHQ-2 ≥2)",
    "spec": "spec — specificity of initial screening",
    "complete": "complete — completion of review and referral",
    "prev_RR": "prev_RR — first-onset rate ratio among prevention participants",
    "c_screen": "c_screen — unit cost of initial screening",
    "c_review": "c_review — unit cost of clinical review",
    "c_unit": "c_unit — staff cost per acute treatment unit-month",
    "c_drug": "c_drug — antidepressant medication cost per treated month",
    "c_maint": "c_maint — post-remission follow-up and drug cost per month",
    "c_prev": "c_prev — upstream group-prevention cost per participant-year",
}

st1 = pd.DataFrame([
    dict(Concept="CES-D-10 items", **{"2011/2013/2015": "dc009–dc018 (health)", "2018": "dc009–dc018 (Cognition)", "2020": "dc016–dc025 (health)", "2021–23": "dc051–dc060 (Cognition_Depression)"}),
    dict(Concept="Reverse-scored items", **{"2011/2013/2015": "dc013, dc016", "2018": "dc013, dc016", "2020": "dc020, dc023", "2021–23": "dc055, dc058"}),
    dict(Concept="Ever diagnosed emotional/psychiatric problem", **{"2011/2013/2015": "Harmonized r1–r3psyche", "2018": "r4psyche", "2020": "da003_11_, da002_11_ + earlier waves", "2021–23": "da011_11_, da012_11_ + earlier waves"}),
    dict(Concept="Current treatment", **{"2011/2013/2015": "Harmonized r1–r3rxpsych", "2018": "r4rxpsych", "2020": "Not asked", "2021–23": "da034_11_"}),
    dict(Concept="Help-seeking belief", **{"2011/2013/2015": "—", "2018": "—", "2020": "—", "2021–23": "da008"}),
    dict(Concept="Interview date", **{"2011/2013/2015": "Harmonized r{w}iwy, r{w}iwm", "2018": "r4iwy, r4iwm", "2020": "Sample_Infor iyear, imonth", "2021–23": "Sample_Infor iyear, imonth"}),
    dict(Concept="Death before next wave", **{"2011/2013/2015": "Harmonized r{w+1}iwstat = 5", "2018": "2020 Sample_Infor died", "2020": "W6 Sample_Infor died", "2021–23": "—"}),
    dict(Concept="Survey weights", **{"2011/2013/2015": "Harmonized r{w}wtresp", "2018": "r4wtresp", "2020": "INDV_weight_ad2", "2021–23": "INDV_weight_post2"}),
])
ast_rows = []
FX = sim["CNY_PER_USD"]
for k, (b, lo, hi, unit, src) in sim["ASSUME"].items():
    if unit.startswith("CNY"):  # report unit costs in USD; keep the CNY source value in Source
        src = f"{src}; CNY {_fnum(b)} ({_fnum(lo)}–{_fnum(hi)}) at {FX} CNY/US$" if lo != hi else f"{src}; CNY {_fnum(b)} at {FX} CNY/US$"
        b, lo, hi, unit = (f"{b / FX:.2f}", f"{lo / FX:.2f}", f"{hi / FX:.2f}", "US$" + unit[3:])
    sp = lib_dist.DIST_SPECS[k]
    dist_txt = {"beta": f"Beta({sp.get('a', 0):.2f}, {sp.get('b', 0):.2f})",
                "lognorm": f"Log-normal(μ={sp.get('mu', 0):.3f}, σ={sp.get('sigma', 0):.3f})",
                "gamma": f"Gamma(k={sp.get('k', 0):.2f}, θ={sp.get('theta', 0):.4g}{' CNY' if unit.startswith('US$') else ''})",
                "truncnorm": f"Truncated normal(μ={sp.get('mu', 0)}, σ={sp.get('sigma', 0)}, [{sp.get('low')}, {sp.get('high')}])"}[sp["dist"]]
    ast_rows.append(dict(Parameter=PARAM_DESC.get(k, k), Base=_fnum(b), Low=_fnum(lo), High=_fnum(hi), Unit=unit,
                         Distribution=dist_txt, Evidence=f"Tier {sp['tier']}", Source=src))
ast_rows.append(dict(Parameter="Mortality rate ratio, CES-D-10 ≥10", Base=f"{est['mort_glm']['HR']:.2f}",
                     Low=f"{est['mort_glm']['HR_lo']:.2f}", High=f"{est['mort_glm']['HR_hi']:.2f}", Unit="rate ratio",
                     Distribution="Log-normal", Source=f"CHARLS Poisson model, {est['mort_glm']['deaths']:,} deaths"))
ast_rows.append(dict(Parameter="First onset, remission and relapse rates", Base="Table 2", Low="—", High="—", Unit="per year",
                     Distribution="Multivariate normal (CTMC)", Source="CHARLS 2011–2023, this study"))
ast_rows.append(dict(Parameter="Baseline recognition hazard and trend",
                     Base=f"{sim['par_b_delta'][0][0]:.4f}; {sim['par_b_delta'][1][0]:+.3f}/yr".replace("-", "−"),
                     Low="—", High="—", Unit="per year", Distribution="Calibrated per PSA draw",
                     Source="Fitted to treated share among CES-D-10 ≥10, 2013–2023"))
ast_rows.append(dict(Parameter="Population structure and projection", Base="WPP 2024 medium", Low="—", High="—",
                     Unit="persons", Distribution="Fixed", Source="UN World Population Prospects 2024"))
st2 = pd.DataFrame(ast_rows)

st3 = pd.DataFrame({
    "Wave interval": OT["interval"],
    "Sex": OT["sex"],
    "Age (years)": OT["ageg"],
    "Adjacent pairs, n": OT["n_pairs"].map(lambda v: f"{int(v):,}"),
    "Mean interval (years)": OT["years"].map(lambda v: f"{v:.2f}"),
    "Negative at start, n": OT["n_neg0"].map(lambda v: f"{int(v):,}"),
    "Negative → positive (%)": (100 * OT["onset"]).map(lambda v: f"{v:.1f}"),
    "Positive at start, n": OT["n_pos0"].map(lambda v: f"{int(v):,}"),
    "Stays positive (%)": (100 * OT["persist"]).map(lambda v: f"{v:.1f}"),
    "Positive → negative (%)": (100 * OT["recover"]).map(lambda v: f"{v:.1f}"),
})

st4_rows = []
for _, r in CAS.iterrows():
    st4_rows.append({
        "Domain": "Care cascade (among CES-D-10 ≥10)",
        "Group / subgroup": r["group"],
        "Respondents, n": f"{int(r['n']):,}",
        "Indicator": "Ever diagnosed with emotional/psychiatric problem",
        "Weighted % (95% CI)": ci(r["dx"], r["dx_lo"], r["dx_hi"]),
    })
    st4_rows.append({
        "Domain": "Care cascade (among CES-D-10 ≥10)",
        "Group / subgroup": r["group"],
        "Respondents, n": f"{int(r['n']):,}",
        "Indicator": "Currently treated for emotional/psychiatric problem",
        "Weighted % (95% CI)": ci(r["rx"], r["rx_lo"], r["rx_hi"]),
    })
for _, r in ATT.iterrows():
    st4_rows.append({
        "Domain": "Help-seeking belief (all respondents)",
        "Group / subgroup": r["group"].replace("CES-D ", "CES-D-10 "),
        "Respondents, n": f"{int(r['n']):,}",
        "Indicator": r["attitude"],
        "Weighted % (95% CI)": ci(r["p"], r["lo"], r["hi"]),
    })
st4 = pd.DataFrame(st4_rows)

st5 = pd.DataFrame({
    "Sex": CAL["sex"],
    "Age (years)": CAL["ageg"],
    "Wave": CAL["wave"].map(WAVE_LABEL),
    "Observed, % (95% CI)": [ci(a, b, c) for a, b, c in zip(CAL.observed, CAL.obs_lo, CAL.obs_hi)],
    "Full model, % (95% UI)": [ci(a, b, c) for a, b, c in zip(CAL.model, CAL.model_lo, CAL.model_hi)],
    "Holdout model, % (95% UI)": [ci(a, b, c) for a, b, c in zip(CAL.holdout, CAL.holdout_lo, CAL.holdout_hi)],
    "Full model error (pp)": [f"{_nz(100 * e, 1):+.1f}".replace("-", "−") for e in CAL.err_model],
    "Holdout error (pp)": [f"{_nz(100 * e, 1):+.1f}".replace("-", "−") for e in CAL.err_holdout],
    "Inside observed 95% CI (full / holdout)": [f"{'Yes' if a else 'No'} / {'Yes' if b else 'No'}"
                                                for a, b in zip(CAL.in_obs_ci_model, CAL.in_obs_ci_holdout)],
})

yrs_all = [y for y in range(2025, 2051)]
ii = [list(np.array(PQ["t"])).index(y) for y in yrs_all]
st6 = pd.DataFrame({
    "Year": yrs_all,
    "Population ≥45 (millions)": [f"{v:.1f}" for v in np.array(PB["pop"])[ii, 0] / MIL],
    "CES-D-10 ≥10, ≥45, millions (95% UI)": [
        f"{m_:.1f} ({l_:.1f} to {h_:.1f})" for m_, l_, h_ in zip(
            np.array(PQ["sym"])[1][ii] / MIL, np.array(PQ["sym"])[0][ii] / MIL, np.array(PQ["sym"])[2][ii] / MIL)],
    "Population ≥65 (millions)": [f"{v:.1f}" for v in np.array(PB["pop65"])[ii, 0] / MIL],
    "CES-D-10 ≥10, ≥65, median (millions)": [f"{v:.1f}" for v in np.array(PQ["sym65"])[1][ii] / MIL],
    "Treated share, median (%)": [f"{100 * v:.2f}" for v in np.array(PQ["T_share"])[1][ii]],
    "Waiting for treatment, median (millions)": [f"{v:.2f}" for v in np.array(PQ["W"])[1][ii] / MIL],
})

dec_rows = []
for nm_, dct in (("Aged ≥45 years", sim["decomp_p"]), ("Aged ≥65 years", sim["decomp65_p"])):
    for per, z in dct.items():
        dec_rows.append({
            "Population group": nm_,
            "Period": per.replace(".5", "").replace("->", "–"),
            "Start count, millions (95% UI)": q(z[:, 3], 1, MIL),
            "End count, millions (95% UI)": q(z[:, 4], 1, MIL),
            "Population size effect (millions)": q(z[:, 0], 1, MIL),
            "Age–sex structure effect (millions)": q(z[:, 1], 1, MIL),
            "Prevalence effect (millions)": q(z[:, 2], 1, MIL),
            "Net change, % (95% UI)": q(100 * (z[:, 4] - z[:, 3]) / z[:, 3], 1),
        })
st6b = pd.DataFrame(dec_rows)

st7 = pd.DataFrame({
    "Rank": range(1, len(AL) + 1),
    "Screening (%)": AL["Screening"].astype(int),
    "Capacity (%)": AL["Capacity"].astype(int),
    "Relapse prevention (%)": AL["Relapse prevention"].astype(int),
    "Upstream prevention (%)": AL["Upstream prevention"].astype(int),
    "Person-years averted (millions)": [fmt(v / MIL, 1) for v in AL["PY_averted"]],
    "Relapses averted (millions)": [fmt(v / MIL, 2) for v in AL["relapse_averted"]],
    "Annual cost (US$ billion)": [f"{v / 1e9:.2f}" for v in AL["cost_annual"]],
    "Waiting in 2041 (millions)": [f"{v / MIL:.1f}" for v in AL["W_2041"]],
})

st8 = pd.DataFrame({
    "Sensitivity variant": SENS["variant"],
    "S1 Screening (millions PY)": [fmt(v / MIL, 1) for v in SENS["S1"]],
    "S2 Capacity +50% (millions PY)": [fmt(v / MIL, 1) for v in SENS["S2"]],
    "S3 Screening + capacity (millions PY)": [fmt(v / MIL, 1) for v in SENS["S3"]],
    "S4 Relapse prevention (millions PY)": [fmt(v / MIL, 1) for v in SENS["S4"]],
    "S5 Upstream prevention (millions PY)": [fmt(v / MIL, 1) for v in SENS["S5"]],
    "Baseline waiting in 2041 (millions)": [f"{v / MIL:.1f}" for v in SENS["W0_2041"]],
    "Baseline utilisation in 2041 (%)": [f"{100 * v:.1f}" for v in SENS["util0_2041"]],
})

coef = pd.DataFrame({
    "Parameter": nm,
    "Estimate": [fmt(v, 3) for v in th],
    "Standard error": [f"{v:.3f}" for v in se],
    "95% CI": [f"{fmt(l_, 3)} to {fmt(h_, 3)}" for l_, h_ in zip(th - 1.96 * se, th + 1.96 * se)],
})
np_ = est["ctmc"]["noperiod"]
LR = 2 * (np_["negll"] - CT["negll"])
dfLR = len(CT["th"]) - len(np_["th"])
from scipy.stats import chi2
pLR = chi2.sf(LR, dfLR)
st9 = coef
SUPP = {
    "SuppTable1_variable_mapping": (st1, "Supplementary Table 1 | CHARLS variables by wave", "Variable names verified against the local codebook dictionaries."),
    "SuppTable2_parameters": (st2, "Supplementary Table 2 | Model parameters, ranges and sources", "Base = distribution mean; Low and High = 2.5th and 97.5th percentiles. Distributions fitted to published estimates "
     "(Beta for probabilities, log-normal for rate ratios, gamma for costs and durations, truncated normal for capacity growth); "
     "evidence tiers: ① meta-analysis, ② single study, ③ point estimate or guideline range with assumed SE, ④ estimated from data, "
     "⑤ assumption. Two-step sensitivity is constrained not to exceed step-1 sensitivity in every draw."),
    "SuppTable3_observed_transitions": (st3, "Supplementary Table 3 | Observed transitions between adjacent waves", "Unweighted proportions among people aged ≥45 years with CES-D-10 recorded at both waves."),
    "SuppTable4_cascade_belief": (st4, "Supplementary Table 4 | Recognition, treatment and help-seeking belief, CHARLS 2021–23", "Weighted percentages with community-clustered 95% confidence intervals."),
    "SuppTable5_calibration_validation": (st5, "Supplementary Table 5 | Observed and modelled prevalence by wave, sex and age", "Full model = calibrated to 2011–2023 (base case with PSA 95% UI); holdout model = transition rates estimated from 2011–2018 only."),
    "SuppTable6_projection_2025_2050": (st6, "Supplementary Table 6 | Baseline projection of depressive symptoms and service demand, 2025–2050", "Baseline scenario S0; medians and 95% UI from 1,000 PSA draws."),
    "SuppTable6b_decomposition": (st6b, "Supplementary Table 6b | Shapley decomposition of projected change in adults with CES-D-10 ≥10", "Three components: population size, age–sex structure and age–sex-specific prevalence; median (95% UI)."),
    "SuppTable7_budget_allocations": (st7, "Supplementary Table 7 | Outcomes of all 35 equal-budget splits (base case, 2027–2041)", f"Annual budget US$ {sim['budget'] / 1e9:.2f} billion (= mean annual cost of S1 Screening)."),
    "SuppTable8_sensitivity": (st8, "Supplementary Table 8 | Structural and parameter sensitivity analyses (base case, person-years averted 2027–2041)", "Each row modifies one structural or parameter assumption; baseline recognition is re-calibrated where model structure changes."),
    "SuppTable9_CTMC_coefficients": (st9, "Supplementary Table 9 | Continuous-time multistate model coefficients (log rates; interval effects; initial-state logits)",
        f"Likelihood-ratio test for interval effects: χ² = {LR:.1f}, df = {dfLR}, P = {pLR:.2g}. Optimiser converged: {CT['success']}; max |gradient| = {CT['grad_max']:.3g}."),
}

for name, (df, title, note) in SUPP.items():
    df.to_csv(TAB_S / f"{name}.csv", index=False, encoding="utf-8-sig")
    to_md(df, TAB_S / f"{name}.md", title, note)

mortality = est["mort_glm"]
K = dict(pbest=pbest5, budget=sim["budget"], HR=[mortality[key] for key in ("HR", "HR_lo", "HR_hi")])
with (WORK / "outputs.pkl").open("wb") as stream:
    pickle.dump(dict(K=K, PR=PR, SENS=SENS, AL=AL, RATES=RATES, CAL=CAL), stream)
