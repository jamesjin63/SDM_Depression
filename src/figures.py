#!/usr/bin/env python3
"""Generate publication figures, panel source data and the formatted table workbook."""
import csv
import sys
import textwrap
import pickle
from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import NullFormatter, ScalarFormatter

from lib_ctmc import INTERVALS
import lib_econ as econ
from lib_panel import AGE_LABELS, WAVE_LABEL

from settings import WORK, FIG, FIG_S, SDD, TAB_MAIN, TAB_S
est = pickle.load(open(WORK / "est.pkl", "rb"))
sim = pickle.load(open(WORK / "sim.pkl", "rb"))
o = pickle.load(open(WORK / "outputs.pkl", "rb"))
K, RATES, PR, CAL, AL, SENS = o["K"], o["RATES"], o["PR"], o["CAL"], o["AL"], o["SENS"]
T1 = est["table1"].set_index("wave")
PREV = est["prev"]
OP, RQ, RB = sim["out_p"], sim["res_p_q"], sim["res_b"]
FX = sim["CNY_PER_USD"]  # costs in sim are 2025 US$; FX only used to rescale label positions
WTP_USD = [(1000, "-", "$1k/PY"), (3000, (0, (3.2, 2.0)), "$3k/PY"), (15000, (0, (1.2, 1.5)), "$15k/PY")]
M = 1e6

# ----------------------------------------------------------------------------- Nature Medicine style
plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.titlesize": 7.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 6.6,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "lines.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "text.color": "#1A1A1A",
    "axes.labelcolor": "#1A1A1A",
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "legend.frameon": False,
    "savefig.dpi": 450,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "axes.titlepad": 6.5,
    "axes.labelpad": 3.0,
})

NPG = dict(
    red="#E64B35", cyan="#4DBBD5", teal="#00A087", navy="#3C5488", salmon="#F39B7F",
    lav="#8491B4", mint="#91D1C2", dred="#DC0000", brown="#7E6148", beige="#B09C85",
    cyan_ink="#167B96", teal_ink="#007A66", lav_ink="#5A678C",
)
INK, SUB, GRID = "#1A1A1A", "#5C6470", "#EAECEF"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
HALO_SM = [pe.withStroke(linewidth=1.6, foreground="white")]

SC = {"S0": "#3A3A3A", "S1": NPG["cyan"], "S2": NPG["navy"], "S3": NPG["red"], "S4": NPG["teal"], "S5": NPG["brown"], "S7": NPG["lav"]}
SC_TXT = {"S0": "#3A3A3A", "S1": NPG["cyan_ink"], "S2": NPG["navy"], "S3": "#C8321E", "S4": NPG["teal_ink"], "S5": NPG["brown"], "S7": NPG["lav_ink"]}
SLS = {"S0": (0, (3.2, 1.6)), "S1": "-", "S2": "-", "S3": "-", "S4": (0, (5, 1.4)), "S5": (0, (1.3, 1.2)), "S7": (0, (4.2, 1.2, 1.1, 1.2))}
SLAB = {
    "S0": "Baseline", "S1": "Screening", "S2": "Capacity +50%", "S3": "Screening + capacity",
    "S4": "Relapse prevention", "S5": "Upstream prevention", "S7": "National targets",
}
ORDER = ["S1", "S2", "S3", "S4", "S5", "S7"]
AGEC = dict(zip(AGE_LABELS, ["#E5B578", "#DE8742", "#BE5124", "#732210"]))
SEXC = {"Men": NPG["navy"], "Women": NPG["red"], "Both": INK}
WX = {1: 2011, 2: 2013, 3: 2015, 4: 2018, 5: 2020, 6: 2022}
WT = [WAVE_LABEL[w] for w in range(1, 7)]
W2, W15 = 180 / 25.4, 120 / 25.4



def panel_hdr(ax, letter, title, dy_pt=6.5):
    # Anchor the letter and title to the same panel, including narrow small multiples.
    for label, offset, size, weight in [(letter, 0, 8, "bold"), (title, 11, 7, "normal")]:
        ax.annotate(label, (0, 1), xycoords="axes fraction", xytext=(offset, dy_pt),
                    textcoords="offset points", va="bottom", ha="left", fontsize=size,
                    fontweight=weight, annotation_clip=False)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    folder = FIG_S if name.startswith("SuppFig") else FIG
    fig.savefig(folder / f"{name}.png", facecolor="white")
    fig.savefig(folder / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def source(key, panels):
    with pd.ExcelWriter(SDD / f"{key}_SourceData.xlsx", engine="openpyxl") as xw:
        for k, df in panels.items():
            df.to_excel(xw, sheet_name=k, index=False)
    pd.concat([df.assign(panel=k) for k, df in panels.items()], ignore_index=True).to_csv(
        SDD / f"{key}_SourceData.csv", index=False, encoding="utf-8-sig"
    )



def qv(a):
    return np.nanpercentile(np.asarray(a), [2.5, 50, 97.5])


def icer_med(a):
    s = np.sort(np.asarray(a, float)[~np.isnan(a)])
    n = len(s)
    idx = 0.50 * (n - 1)
    i0, i1 = int(np.floor(idx)), int(np.ceil(idx))
    return np.inf if (np.isinf(s[i0]) or np.isinf(s[i1])) else s[i0] + (idx - i0) * (s[i1] - s[i0])


def _nz(v, k=1):
    return 0.0 if abs(round(float(v), k)) == 0 else float(v)


def scen_legend(fig, keys, y=0.985, ncol=4, x=0.5):
    h = [Line2D([], [], color=SC[k], ls=SLS[k], lw=1.6, label=f"{k}  {SLAB[k]}") for k in keys]
    fig.legend(
        handles=h, loc="lower center", bbox_to_anchor=(x, y), ncol=ncol,
        fontsize=6.2, handlelength=2.4, columnspacing=1.4, labelspacing=0.35,
    )


# ============================================================================= Fig 1  Model structure and policy levers
# Standard stock-and-flow notation (stocks, pipes with valves, clouds, polarity links, loop identifiers); see fig1_stockflow.py
import fig1_stockflow

fig1_stockflow.draw(FIG, width_in=W2 - 0.13)
source("Fig1", {"a": pd.DataFrame(
    [dict(element="stock", name=n) for n in (
        "N never depressed", "U symptomatic unrecognised", "W recognised waiting",
        "T acute treatment", "M post-remission care", "R remitted no care")] +
    [dict(element="policy zone", name=n) for n in (
        "S5 upstream prevention: onset", "S1 screening: recognition",
        "S2 capacity: treatment start", "S4 relapse prevention: post-remission care")]
)})

# ============================================================================= Fig 2  Burden and care gap
fig, axs = plt.subplots(2, 2, figsize=(W2, 4.95), gridspec_kw=dict(hspace=0.56, wspace=0.35))

ax = axs[0, 0]
sda = []
for ag in AGE_LABELS:
    d = PREV[(PREV.sex == "Both") & (PREV.ageg == ag)].sort_values("wave")
    x = d.wave.map(WX)
    ax.fill_between(x, 100 * d.lo, 100 * d.hi, color=AGEC[ag], alpha=0.20, lw=0)
    ax.plot(x, 100 * d.p, color=AGEC[ag], marker="o", ms=2.8, lw=1.25, label=ag)
    sda.append(d.assign(year=x))
ax.set_xticks(list(WX.values()), WT)
ax.set_xlim(2010.3, 2022.7)
ax.set_ylabel("CES-D-10 ≥10, weighted (%)")
ax.set_ylim(15, 58)
grid(ax)
ax.legend(ncol=4, loc="upper right", fontsize=5.8,
          handlelength=1.4, columnspacing=0.75, borderaxespad=0.2)
panel_hdr(ax, "a", "Depressive symptoms by age")

ax = axs[0, 1]
sdb = []
for sx, lab in (("Women", "Women"), ("Both", "Both sexes"), ("Men", "Men")):
    d = PREV[(PREV.sex == sx) & (PREV.ageg == "All ≥45")].sort_values("wave")
    x = d.wave.map(WX)
    if sx != "Both":
        ax.fill_between(x, 100 * d.lo, 100 * d.hi, color=SEXC[sx], alpha=0.16, lw=0)
    ax.plot(x, 100 * d.p, color=SEXC[sx], marker="o" if sx != "Both" else None, ms=2.8,
            lw=1.25 if sx != "Both" else 1.0, ls="-" if sx != "Both" else (0, (3.2, 1.6)), label=lab)
    sdb.append(d.assign(year=x))
ax.set_xticks(list(WX.values()), WT)
ax.set_xlim(2010.3, 2022.7)
ax.set_ylabel("CES-D-10 ≥10, weighted (%)")
ax.set_ylim(15, 58)
grid(ax)
ax.legend(ncol=3, loc="upper right", fontsize=5.9, handlelength=1.6, columnspacing=0.9, borderaxespad=0.2)
panel_hdr(ax, "b", "Depressive symptoms by sex")

ax = axs[1, 0]
d_dx = T1[T1["dx_p"].notna()]
x_dx = d_dx.index.map(WX)
ax.errorbar(x_dx, 100 * d_dx["dx_p"], yerr=[100 * (d_dx["dx_p"] - d_dx["dx_lo"]), 100 * (d_dx["dx_hi"] - d_dx["dx_p"])],
            color=NPG["navy"], marker="s", ms=3.0, lw=1.25, capsize=1.8, elinewidth=0.75, label="Ever diagnosed")

d_rx1 = T1.loc[[1, 2, 3, 4]]
ax.errorbar(d_rx1.index.map(WX), 100 * d_rx1["rx_p"],
            yerr=[100 * (d_rx1["rx_p"] - d_rx1["rx_lo"]), 100 * (d_rx1["rx_hi"] - d_rx1["rx_p"])],
            color=NPG["red"], marker="o", ms=3.0, lw=1.25, capsize=1.8, elinewidth=0.75, label="Currently treated")
ax.plot([WX[4], WX[6]], [100 * T1.loc[4, "rx_p"], 100 * T1.loc[6, "rx_p"]], color=NPG["red"], lw=1.0, ls=(0, (2.5, 1.8)), alpha=0.8)
ax.errorbar([WX[6]], [100 * T1.loc[6, "rx_p"]],
            yerr=[[100 * (T1.loc[6, "rx_p"] - T1.loc[6, "rx_lo"])], [100 * (T1.loc[6, "rx_hi"] - T1.loc[6, "rx_p"])]],
            color=NPG["red"], marker="o", ms=3.0, lw=1.25, capsize=1.8, elinewidth=0.75)

ax.set_xticks(list(WX.values()), WT)
ax.set_xlim(2010.3, 2023.9)
ax.set_ylabel("Share among CES-D-10 ≥10 (%)")
ax.set_ylim(0, 11.2)
grid(ax)
ax.legend(loc="upper left", fontsize=6.0, borderaxespad=0.3)
ax.text(2022.45, 100 * T1.loc[6, "dx_p"], f"{100 * T1.loc[6, 'dx_p']:.1f}%", color=NPG["navy"],
        fontsize=6.1, fontweight="bold", va="center", ha="left", path_effects=HALO)
ax.text(2022.45, 100 * T1.loc[6, "rx_p"], f"{100 * T1.loc[6, 'rx_p']:.1f}%", color="#C8321E",
        fontsize=6.1, fontweight="bold", va="center", ha="left", path_effects=HALO)

panel_hdr(ax, "c", "Care gap: recognition and treatment")

ax = axs[1, 1]
ATT = est["attitude"]
cols = {"Illness — see a doctor": NPG["navy"], "Not illness — cheer up": NPG["red"], "Don't know": "#B8C0CC"}
left = np.zeros(2)
y_pos = np.array([0.32, 1.12])
for a, c in cols.items():
    v = ATT[ATT.attitude == a].set_index("group").p.reindex(["CES-D <10", "CES-D ≥10"]).values
    ax.barh(y_pos, 100 * v, left=100 * left, color=c, height=0.46, label=a, edgecolor="white", lw=0.6)
    for j in range(2):
        cx = 100 * (left[j] + v[j] / 2)
        if v[j] >= 0.10:
            ax.text(cx, y_pos[j], f"{100 * v[j]:.0f}%", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white")
        else:
            ax.text(100 * left[j] + 100 * v[j] / 2, y_pos[j] - 0.30, f"{100 * v[j]:.0f}%", ha="center", va="bottom", fontsize=5.7, color=SUB)
    left += v
ax.set_yticks(y_pos, ["CES-D-10 <10", "CES-D-10 ≥10"])
ax.set_ylim(-0.22, 1.68)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Weighted share (%), 2021–23")
ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(-0.02, 1.02), fontsize=5.7, handlelength=1.0, columnspacing=0.8, labelspacing=0.25)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
panel_hdr(ax, "d", "Beliefs about seeking care")

save(fig, "Fig2_burden_and_care_gap")
source("Fig2", {
    "a": pd.concat(sda)[["wave", "year", "ageg", "p", "lo", "hi", "n"]],
    "b": pd.concat(sdb)[["wave", "year", "sex", "p", "lo", "hi", "n"]],
    "c": T1.reset_index()[["wave", "dx_p", "dx_lo", "dx_hi", "rx_p", "rx_lo", "rx_hi"]],
    "d": ATT,
})

# ============================================================================= Fig 3  Transitions
OT, FR = est["obs_trans"], est["first_vs_recur"]
fig = plt.figure(figsize=(W2, 4.75))
gs = fig.add_gridspec(2, 6, hspace=0.58, wspace=0.62, height_ratios=[1.05, 1.05])

ax = fig.add_subplot(gs[0, :3])
ob = OT[(OT.sex == "Both") & (OT.ageg == "All ≥45")].reset_index(drop=True)
xx = np.arange(len(ob))
for k, (col, c, lab) in enumerate((
    ("onset", NPG["cyan"], "Negative → positive"),
    ("persist", NPG["red"], "Stays positive"),
    ("recover", NPG["navy"], "Positive → negative"),
)):
    ax.bar(xx + (k - 1) * 0.25, 100 * ob[col], width=0.24, color=c, edgecolor="white", lw=0.35, label=lab)
ax.set_xticks(xx, [f"{a}\n({y:.1f} y)" for a, y in zip(ob.interval, ob.years)])
ax.set_ylabel("Adjacent-wave pairs (%)")
ax.set_ylim(0, 84)
ax.set_xlim(-0.55, len(ob) - 0.45)
grid(ax)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=5.7, handlelength=0.95, columnspacing=0.65)
panel_hdr(ax, "a", "Symptoms come and go between waves")

ax = fig.add_subplot(gs[0, 3:])
xx = np.arange(len(FR))
ax.bar(xx - 0.18, 100 * FR.p_never, 0.35, color=NPG["cyan"], edgecolor="white", lw=0.35, label="Never positive before")
ax.bar(xx + 0.18, 100 * FR.p_remitted, 0.35, color=NPG["red"], edgecolor="white", lw=0.35, label="Positive before, negative at last wave")
for i, r in FR.iterrows():
    ax.text(i + 0.18, 100 * r.p_remitted + 1.4, f"×{r.ratio:.1f}", ha="center", va="bottom",
            fontsize=6.0, fontweight="bold", color="#C8321E")
ax.set_xticks(xx, FR.label)
ax.set_ylabel("Positive at wave (%)")
ax.set_ylim(0, 58)
ax.set_xlim(-0.55, len(FR) - 0.45)
grid(ax)
ax.legend(loc="upper center", ncol=2, fontsize=5.7, handlelength=1.0, columnspacing=0.9, borderaxespad=0.25)
panel_hdr(ax, "b", "Prior history predicts recurrence")

names = {"onset": ("c", "First onset (N→D)"), "remission": ("d", "Remission (D→R)"), "relapse": ("e", "Relapse (R→D)")}
for i, tr in enumerate(("onset", "remission", "relapse")):
    ax = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
    d = RATES[RATES.transition == tr]
    for gg in range(4):
        if gg % 2 == 0:
            ax.axhspan(gg - 0.42, gg + 0.42, color="#F7F8FA", zorder=0)
    for si, sx in enumerate(("Men", "Women")):
        dd = d[d.sex == sx]
        y = np.arange(4) + (si - 0.5) * 0.26
        ax.errorbar(
            100 * dd.rate, y, xerr=[100 * (dd.rate - dd.lo), 100 * (dd.hi - dd.rate)],
            fmt="o", color=SEXC[sx], ms=3.4, mec="white", mew=0.4, capsize=1.8, elinewidth=0.85, label=sx, zorder=3,
        )
    ax.set_yticks(range(4), AGE_LABELS)
    ax.set_ylim(-0.55, 3.55)
    ax.invert_yaxis()
    ax.set_xlim(0, 62 if tr != "onset" else 14.5)
    ax.set_xlabel("Rate per 100 person-years")
    if i == 0:
        ax.set_ylabel("Age (years)")
        ax.legend(loc="lower left", fontsize=5.9, handletextpad=0.3, borderaxespad=0.3)
    grid(ax, "x")
    panel_hdr(ax, *names[tr])

save(fig, "Fig3_transition_rates")
source("Fig3", {
    "a": ob, "b": FR,
    "c": RATES[RATES.transition == "onset"],
    "d": RATES[RATES.transition == "remission"],
    "e": RATES[RATES.transition == "relapse"],
})

# ============================================================================= Fig 4  Calibration and validation
fig, axs = plt.subplots(2, 2, figsize=(W2, 5.05), gridspec_kw=dict(hspace=0.52, wspace=0.34))
t = np.asarray(RQ["S0"]["t"])
sh = sim["sym_share_q"]
HT = sim["hold_traj"]
th = np.asarray(HT["t"])
xticks_4 = [2011, 2016, 2021, 2026, 2031, 2036, 2041]

ax = axs[0, 0]
ax.axvspan(2023.6, 2041.5, color="#F3F5F8", lw=0, zorder=0)
ax.axvline(2023.6, color="#9AA2AC", lw=0.6, ls=":")
ax.text(2032.5, 46.2, "Projection", color=SUB, fontsize=5.9, ha="center")
ax.fill_between(t, 100 * sh[0], 100 * sh[2], color=NPG["navy"], alpha=0.18, lw=0)
ax.plot(t, 100 * sh[1], color=NPG["navy"], lw=1.35, label="Full model (95% UI)")
mh = th >= 2018
ax.fill_between(th[mh], 100 * HT["share"][0][mh], 100 * HT["share"][2][mh], color=NPG["salmon"], alpha=0.28, lw=0)
ax.plot(th[mh], 100 * HT["share"][1][mh], color=NPG["red"], lw=1.15, ls=(0, (3.2, 1.5)), label="Holdout model (fit ≤2018)")
d = PREV[(PREV.sex == "Both") & (PREV.ageg == "All ≥45")].sort_values("wave")
ax.errorbar(d.wave.map(WX), 100 * d.p, yerr=[100 * (d.p - d.lo), 100 * (d.hi - d.p)],
            fmt="o", color=INK, ms=3.2, capsize=1.6, elinewidth=0.8, label="CHARLS, weighted (95% CI)", zorder=5)
ax.set_ylim(20, 48.5)
ax.set_xlim(2010.5, 2041.5)
ax.set_xticks(xticks_4)
ax.set_ylabel("CES-D-10 ≥10, aged ≥45 (%)")
grid(ax)
ax.legend(loc="upper left", fontsize=5.7, labelspacing=0.28, frameon=True, framealpha=1, facecolor="white", edgecolor="none")
panel_hdr(ax, "a", "Symptom prevalence, 2011–2041")

ax = axs[0, 1]
ts = RQ["S0"]["T_share"]
ax.axvspan(2023.6, 2041.5, color="#F3F5F8", lw=0, zorder=0)
ax.axvline(2023.6, color="#9AA2AC", lw=0.6, ls=":")
ax.text(2032.5, 4.18, "Projection", color=SUB, fontsize=5.9, ha="center")
ax.fill_between(t, 100 * ts[0], 100 * ts[2], color=NPG["navy"], alpha=0.18, lw=0)
ax.plot(t, 100 * ts[1], color=NPG["navy"], lw=1.35, label="Full model (95% UI)")
obs = T1.rx_p.dropna()
ax.errorbar([WX[w] for w in obs.index], 100 * obs.values,
            yerr=[100 * (obs - T1.rx_lo.dropna()).values, 100 * (T1.rx_hi.dropna() - obs).values],
            fmt="o", color=INK, ms=3.2, capsize=1.6, elinewidth=0.8, label="CHARLS, weighted (95% CI)", zorder=5)
ax.set_xlim(2010.5, 2041.5)
ax.set_xticks(xticks_4)
ax.set_ylim(0, 4.45)
ax.set_ylabel("Treated among CES-D-10 ≥10 (%)")
grid(ax)
ax.legend(loc="upper left", fontsize=5.7)
panel_hdr(ax, "b", "Treated share (calibration target)")

ax = axs[1, 0]
cb = sim["comp_b"]
tb = np.asarray(RB["S0"]["t"])
order_c = [
    ("N", "Never depressed (N)", "#DCE2EC"),
    ("R", "Remitted, no care (R)", NPG["mint"]),
    ("U", "Unrecognised (U)", NPG["salmon"]),
    ("M", "Post-remission care (M)", NPG["teal"]),
    ("W", "Waiting (W)", NPG["red"]),
    ("T", "Acute treatment (T)", NPG["navy"]),
]
ax.stackplot(tb, *[100 * cb[k] for k, _, _ in order_c], colors=[c for _, _, c in order_c], labels=[l for _, l, _ in order_c], lw=0.2, edgecolor="white")
ax.text(2026, 13, "Never depressed (N)", fontsize=5.8, color="#3A4556", ha="center", va="center", fontweight="bold")
ax.text(2026, 45, "Remitted, no care (R)", fontsize=5.8, color="#1D5B50", ha="center", va="center", fontweight="bold")
ax.text(2026, 80, "Symptomatic, unrecognised (U)", fontsize=5.8, color="#7A2D1D", ha="center", va="center", fontweight="bold")
ax.annotate("M + W + T (~1.8%)", xy=(2033, 99.1), xytext=(2029, 92.5), fontsize=5.5, color=INK, ha="center",
            arrowprops=dict(arrowstyle="->", lw=0.6, color=INK), path_effects=HALO_SM)
ax.set_xlim(2011, 2041)
ax.set_xticks(xticks_4)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of adults aged ≥45 (%)")
ax.set_xlabel("Year")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=5.5, handlelength=0.95, columnspacing=0.7)
panel_hdr(ax, "c", "Baseline state composition")

ax = axs[1, 1]
c1 = CAL
ax.plot([12, 60], [12, 60], color="#B0B7C0", lw=0.8, ls="--", zorder=1)
s14 = c1[c1.wave <= 4]
s56 = c1[c1.wave >= 5]
ax.scatter(100 * s14.observed, 100 * s14.model, s=13, color=NPG["navy"], alpha=0.85, edgecolor="white", lw=0.3, zorder=3)
ax.scatter(100 * s56.observed, 100 * s56.model, s=15, color=NPG["cyan"], edgecolor="white", lw=0.3, zorder=3.5)
ax.scatter(100 * s56.observed, 100 * s56.holdout, s=16, facecolor="none", edgecolor=NPG["red"], lw=0.9, marker="D", zorder=4)
ax.set_xlim(13, 60)
ax.set_ylim(13, 60)
ax.set_xticks([15, 25, 35, 45, 55])
ax.set_yticks([15, 25, 35, 45, 55])
ax.set_xlabel("Observed prevalence (%)")
ax.set_ylabel("Modelled prevalence (%)")
grid(ax, "both")

leg_d = ax.legend(
    handles=[
        Line2D([], [], marker="o", ls="", color=NPG["navy"], ms=3.5, label="2011–18 full"),
        Line2D([], [], marker="o", ls="", color=NPG["cyan"], ms=3.5, label="2020–23 full"),
        Line2D([], [], marker="D", ls="", mfc="none", mec=NPG["red"], mew=0.9, ms=3.5, label="2020–23 holdout"),
    ],
    loc="upper left", fontsize=6, handletextpad=0.3, labelspacing=0.3, frameon=False,
    facecolor="white", edgecolor="#E2E6EC", framealpha=0.95, borderpad=0.4,
)
leg_d.get_frame().set_linewidth(0.5)
ax.set_aspect("equal", adjustable="box")
panel_hdr(ax, "d", "48 sex × age × wave cells")

save(fig, "Fig4_calibration_validation")
source("Fig4", {
    "a": pd.DataFrame(dict(year=t, model_med=sh[1], model_lo=sh[0], model_hi=sh[2])).merge(
        pd.DataFrame(dict(year=th, holdout_med=HT["share"][1], holdout_lo=HT["share"][0], holdout_hi=HT["share"][2])), how="left"),
    "b": pd.DataFrame(dict(year=t, model_med=ts[1], model_lo=ts[0], model_hi=ts[2])),
    "c": pd.DataFrame({"year": tb, **{k: cb[k] for k, _, _ in order_c}}),
    "d": CAL,
})

# ============================================================================= Fig 5  Scenario trajectories + heatmap
IND = [
    ("sym", "Symptomatic (U+W+T)", M, "Millions", -1, (165, 305)),
    ("U", "Unrecognised (U)", M, "Millions", -1, (165, 290)),
    ("detect", "Newly recognised / yr", M, "Millions/yr", +1, (0, 58)),
    ("W", "Waiting for care (W)", M, "Millions", -1, (0, 60)),
    ("T", "Acute treatment (T)", M, "Millions", +1, (0, 15.5)),
    ("M", "Post-remission care (M)", M, "Millions", +1, (0, 21)),
    ("relapse", "Relapses / yr", M, "Millions/yr", -1, (85, 132)),
    ("T_share", "Treated share", 0.01, "Share (%)", +1, (0, 5.8)),
]
IND_FULL = {
    "sym": "Symptomatic (U+W+T)", "U": "Unrecognised (U)", "detect": "Newly recognised per year",
    "W": "Waiting for treatment (W)", "T": "In acute treatment (T)", "M": "In post-remission care (M)",
    "relapse": "Relapses per year", "T_share": "Treated share of symptomatic",
}

fig = plt.figure(figsize=(W2, 6.45))
gs = fig.add_gridspec(3, 4, left=0.14, right=0.97, top=0.86, bottom=0.13, height_ratios=[1, 1, 1.8], hspace=0.68, wspace=0.64)
keys = ["S0"] + ORDER
m = (t >= 2023) & (t <= 2041)
trj = {}

for i, (kk, short_title, sc_, unit, _, ylm) in enumerate(IND):
    ax = fig.add_subplot(gs[i // 4, i % 4])
    for k in keys:
        q_ = np.asarray(RQ[k][kk])
        ax.fill_between(t[m], q_[0][m] / sc_, q_[2][m] / sc_, color=SC[k], alpha=0.075, lw=0)
        ax.plot(t[m], q_[1][m] / sc_, color=SC[k], ls=SLS[k], lw=1.15 if k != "S3" else 1.55, zorder=3 if k != "S3" else 4)
        trj[f"{kk}_{k}_med"] = q_[1][m] / sc_
        trj[f"{kk}_{k}_lo"] = q_[0][m] / sc_
        trj[f"{kk}_{k}_hi"] = q_[2][m] / sc_
    ax.axvline(2027, color="#8C959F", lw=0.6, ls=":")
    ax.set_xlim(2023, 2041)
    ax.set_xticks([2023, 2027, 2034, 2041], ["2023", "2027", "2034", "2041"])
    ax.set_ylabel(unit, labelpad=2.0)
    ax.set_ylim(*ylm)
    grid(ax)
    panel_hdr(ax, "abcdefgh"[i], ["Symptomatic", "Unrecognised", "Newly recognised", "Waiting", "Acute treatment", "Post-remission care", "Relapses", "Treated share"][i], dy_pt=6.0)

scen_legend(fig, keys, y=0.93, ncol=4)

# Panel i — Heatmap
axh = fig.add_subplot(gs[2, :])
yrs = (2031, 2036, 2041)
P = sim["pct"]
vals = np.full((len(ORDER), len(IND) * 3), np.nan)
lo_ = np.full_like(vals, np.nan)
hi_ = np.full_like(vals, np.nan)
for r, k in enumerate(ORDER):
    for c, (kk, *_rest) in enumerate(IND):
        for j, y in enumerate(yrs):
            q_ = P[(k, kk, y)]
            vals[r, 3 * c + j], lo_[r, 3 * c + j], hi_[r, 3 * c + j] = q_[1], q_[0], q_[2]

direction = np.repeat([d_ for *_x, d_, _yl in IND], 3)
score = vals * direction
cmap = LinearSegmentedColormap.from_list("fav", [NPG["red"], "#FBE3DE", "#FFFFFF", "#DDE3F0", NPG["navy"]])
norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=60)
# Eight outcome rows; each scenario has three adjacent time horizons.
def outcome_rows(array):
    return array.reshape(len(ORDER), len(IND), 3).transpose(1, 0, 2).reshape(len(IND), -1)


display_score = outcome_rows(score)
axh.imshow(display_score, cmap=cmap, norm=norm, aspect="auto")
for column in range(3, display_score.shape[1], 3):
    axh.axvline(column - 0.5, color="white", lw=1.4)
for row in range(1, len(IND)):
    axh.axhline(row - 0.5, color="white", lw=0.6)
for row, column in np.ndindex(display_score.shape):
    scenario, horizon = divmod(column, 3)
    pos = scenario, row * 3 + horizon
    v = vals[pos]
    crosses = lo_[pos] <= 0 <= hi_[pos]
    if abs(v) < 0.05 or (crosses and abs(v) < 0.5):
        label = "0"
    elif abs(v) < 1:
        label = f"{v:+.1f}"
    else:
        label = f"{v:+.0f}"
    rgb = cmap(norm(display_score[row, column]))[:3]
    linear = [((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in rgb]
    luminance = np.dot(linear, [0.2126, 0.7152, 0.0722])
    text_color = "white" if luminance < 0.18 else (SUB if crosses and luminance > 0.68 else "#111111")
    axh.text(column, row, label.replace("-", "−"), ha="center", va="center", fontsize=6,
             color=text_color, fontstyle="italic" if crosses else "normal")
axh.set_xticks(range(len(ORDER) * 3), ["5", "10", "15"] * len(ORDER))
axh.set_yticks(range(len(IND)), ["Symptomatic", "Unrecognised", "Newly recognised", "Waiting",
                                   "Acute treatment", "Post-remission care", "Relapses", "Treated share"])
axh.set_xlabel("Years from policy start")
axh.tick_params(length=0, pad=3)
for sp in axh.spines.values():
    sp.set_visible(False)
for idx, scenario in enumerate(ORDER):
    axh.text(3 * idx + 1, -0.58, scenario, ha="center", va="bottom", fontsize=6.2, fontweight="bold")
panel_hdr(axh, "i", "Change from baseline (%)", dy_pt=13)
heatmap_box = axh.get_position()
cax = fig.add_axes([heatmap_box.x0 + (heatmap_box.width - 0.31) / 2, 0.043, 0.31, 0.012])
cb_ = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal", ticks=[-60, 0, 60])
cb_.set_ticklabels(["≤−60", "0", "≥60"])
cb_.ax.tick_params(labelsize=5.6, length=2)
cb_.outline.set_visible(False)
save(fig, "Fig5_scenario_trajectories_heatmap")

hm = []
for r, k in enumerate(ORDER):
    for c, (kk, *_r) in enumerate(IND):
        lab = IND_FULL[kk]
        for j, y in enumerate(yrs):
            hm.append(dict(
                scenario=k, label=SLAB[k], indicator=lab, year=y, years_after_start=y - 2026,
                pct_median=vals[r, 3 * c + j], pct_lo=lo_[r, 3 * c + j], pct_hi=hi_[r, 3 * c + j],
            ))
HM = pd.DataFrame(hm)
source("Fig5", {
    **{"abcdefgh"[i]: pd.DataFrame({"year": t[m], **{k_: v_ for k_, v_ in trj.items() if k_.startswith(IND[i][0] + "_")}})
       for i in range(8)},
    "i": HM,
})
if not np.isfinite(vals).all():
    raise ValueError("Non-finite scenario change in Figure 5.")

# ============================================================================= Fig 6  Scenario impact summary
fig = plt.figure(figsize=(W2, 5.65))
gs_outer = fig.add_gridspec(2, 1, hspace=0.52, height_ratios=[1.0, 1.08])
gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.51, width_ratios=[1.0, 0.98])
gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.36, width_ratios=[1.0, 1.0])

# Panel a
ax = fig.add_subplot(gs_top[0])
cy = sim["cum_years"]
for k in ORDER:
    q_ = sim["cum_av"][k] / M
    ax.fill_between(cy, q_[0], q_[2], color=SC[k], alpha=0.10, lw=0)
    ax.plot(cy, q_[1], color=SC[k], ls=SLS[k], lw=1.25 if k != "S3" else 1.65)
ax.axhline(0, color=INK, lw=0.65)
ax.set_xlim(2027, 2041)
ax.set_xticks([2027, 2031, 2036, 2041])
ax.set_ylabel("Cumulative PY averted (millions)")
ax.set_xlabel("Year")
grid(ax)
panel_hdr(ax, "a", "Benefit accumulates over time")

# Panel b
ax = fig.add_subplot(gs_top[1])
srt = sorted(ORDER, key=lambda k: np.median(OP[k]["PY_averted"]))
for idx_r in range(len(srt)):
    if idx_r % 2 == 1:
        ax.axhspan(idx_r - 0.44, idx_r + 0.44, color="#F7F8FA", zorder=0)
for i, k in enumerate(srt):
    lo, md, hi = qv(OP[k]["PY_averted"] / M)
    ax.plot([lo, hi], [i, i], color=SC[k], lw=1.8, solid_capstyle="round", zorder=3)
    ax.plot(md, i, "o", color=SC[k], ms=5.2, mec="white", mew=0.65, zorder=4)
    cpy = econ.icer(OP[k])
    tr_ = ax.get_yaxis_transform()
    ax.text(1.15, i, f"{md:.1f}".replace("-", "−"), va="center", ha="right", fontsize=6.0, fontweight="bold", color=SC_TXT[k], transform=tr_)
    ax.text(1.18, i, f"${cpy:,.0f}" if np.isfinite(cpy) else "—", va="center", ha="left", fontsize=5.8, color=SUB, transform=tr_)
ax.text(1.15, len(srt) - 0.35, "Median", ha="right", fontsize=5.5, fontweight="bold", color=SUB, transform=ax.get_yaxis_transform())
ax.text(1.18, len(srt) - 0.35, "ICER, US$", ha="left", fontsize=5.5, fontweight="bold", color=SUB, transform=ax.get_yaxis_transform())
ax.axvline(0, color=INK, lw=0.65)
ax.set_yticks(range(len(srt)), srt, fontsize=5.9)
ax.set_ylim(-0.55, len(srt) - 0.45)
ax.set_xlim(-62, 152)
ax.set_xticks([-50, 0, 50, 100, 150])
ax.set_xlabel("Person-years averted, 2027–2041 (millions)")
grid(ax, "x")
panel_hdr(ax, "b", "Scenario ranking with 95% UI")

# Panel c — Relapses vs symptomatic years (leader lines avoid all overlap near origin and S4)
ax = fig.add_subplot(gs_bot[0])
ax.axhline(0, color="#666666", lw=0.65, zorder=1)
ax.axvline(0, color="#666666", lw=0.65, zorder=1)
c_offsets = {
    "S4": (-38, 41, False),
    "S5": (18, 15, True),
    "S1": (-24, -15, True),
    "S2": (30, 8, True),
    "S7": (60, -11, False),
    "S3": (100, -42, False),
}
for k in ORDER:
    x_ = qv(OP[k]["PY_averted"] / M)
    y_ = qv(OP[k]["relapse_averted"] / M)
    ax.plot([x_[0], x_[2]], [y_[1], y_[1]], color=SC[k], lw=0.95, zorder=2)
    ax.plot([x_[1], x_[1]], [y_[0], y_[2]], color=SC[k], lw=0.95, zorder=2)
    ax.plot(x_[1], y_[1], "o", color=SC[k], ms=5.0, mec="white", mew=0.6, zorder=4)
    tx, ty, use_arrow = c_offsets[k]
    if use_arrow:
        ax.annotate(
            k, xy=(x_[1], y_[1]), xytext=(tx, ty), fontsize=6.1, fontweight="bold", color=SC_TXT[k],
            ha="center", va="center", path_effects=HALO, zorder=5,
            arrowprops=dict(arrowstyle="-", lw=0.65, color=SC_TXT[k], shrinkA=1, shrinkB=2.5),
        )
    else:
        ax.text(tx, ty, k, color=SC_TXT[k], fontsize=6.2, fontweight="bold", ha="center", va="center", path_effects=HALO, zorder=5)

ax.text(0.98, 0.97,
        "Upper left: fewer relapses, more symptomatic years\n"
        "Lower right: more relapses, fewer symptomatic years",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=SUB,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.set_xlim(-62, 152)
ax.set_ylim(-71, 78)
ax.set_xlabel("Person-years averted (millions)")
ax.set_ylabel("Relapses averted (millions)")
grid(ax, "both")
panel_hdr(ax, "c", "Relapses vs symptomatic person-years")

# Panel d — Cost and effect (non-overlapping WTP labels and scenario callouts)
ax = fig.add_subplot(gs_bot[1])
D_YMAX = 120.0  # US$ bn
for cpy, ls_, ltxt in WTP_USD:
    xmax_line = min(150.0, 0.94 * D_YMAX * 1e9 / M / cpy)
    xs = np.linspace(0, xmax_line, 50)
    ax.plot(xs, xs * M * cpy / 1e9, color="#B2B8C2", lw=0.75, ls=ls_, zorder=1)
    ax.text(xmax_line + 2, xmax_line * M * cpy / 1e9, ltxt, fontsize=5.5, color=SUB, ha="left", va="center",
            path_effects=HALO_SM, zorder=2)

d_offsets = {  # y in US$ bn
    "S4": (-33, 232 / FX, False),
    "S1": (-16, 95 / FX, True),
    "S5": (16, 535 / FX, True),
    "S2": (22, 37, False),
    "S7": (57, 57, False),
    "S3": (99, 76, False),
}
for k in ORDER:
    x_ = qv(OP[k]["PY_averted"] / M)
    y_ = qv(OP[k]["cost_total"] / 1e9)
    ax.plot([x_[0], x_[2]], [y_[1], y_[1]], color=SC[k], lw=0.95, zorder=3)
    ax.plot([x_[1], x_[1]], [y_[0], y_[2]], color=SC[k], lw=0.95, zorder=3)
    ax.plot(x_[1], y_[1], "o", color=SC[k], ms=5.0, mec="white", mew=0.6, zorder=4)
    tx, ty, use_arrow = d_offsets[k]
    if use_arrow:
        ax.annotate(
            k, xy=(x_[1], y_[1]), xytext=(tx, ty), fontsize=6.1, fontweight="bold", color=SC_TXT[k],
            ha="center", va="center", path_effects=HALO, zorder=5,
            arrowprops=dict(arrowstyle="-", lw=0.65, color=SC_TXT[k], shrinkA=1, shrinkB=2.5),
        )
    else:
        ax.text(tx, ty, k, color=SC_TXT[k], fontsize=6.2, fontweight="bold", ha="center", va="center", path_effects=HALO, zorder=5)

ax.axvline(0, color="#666666", lw=0.65, zorder=1)
ax.set_xlim(-62, 152)
ax.set_ylim(0, D_YMAX)
ax.set_xlabel("Person-years averted (millions)")
ax.set_ylabel("Incremental cost, 2027–2041 (US$ bn)")
grid(ax, "both")
panel_hdr(ax, "d", "Incremental cost and health gain")

scen_legend(fig, ORDER, y=0.955, ncol=3)
save(fig, "Fig6_scenario_impact_summary")
source("Fig6", {
    "a": pd.DataFrame({"year": cy, **{f"{k}_{s}": sim["cum_av"][k][i] for k in ORDER for i, s in enumerate(("lo", "med", "hi"))}}),
    "b": pd.DataFrame([dict(scenario=k, lo=qv(OP[k]["PY_averted"])[0], med=qv(OP[k]["PY_averted"])[1], hi=qv(OP[k]["PY_averted"])[2],
                            ICER_usd_per_PY=float(econ.icer(OP[k])) if np.isfinite(econ.icer(OP[k])) else "Dominated") for k in ORDER]),
    "c": pd.DataFrame([dict(scenario=k, PY=qv(OP[k]["PY_averted"])[1], relapse=qv(OP[k]["relapse_averted"])[1],
                            relapse_lo=qv(OP[k]["relapse_averted"])[0], relapse_hi=qv(OP[k]["relapse_averted"])[2]) for k in ORDER]),
    "d": pd.DataFrame([dict(scenario=k, PY=qv(OP[k]["PY_averted"])[1], cost=qv(OP[k]["cost_total"])[1],
                            cost_lo=qv(OP[k]["cost_total"])[0], cost_hi=qv(OP[k]["cost_total"])[2]) for k in ORDER]),
})

# ============================================================================= Fig 7  Equal-budget comparison and robustness
EQ = sim["eq_p"]
LEV = ["Screening", "Capacity", "Relapse prevention", "Upstream prevention", "Best mix"]
LEVC = {"Screening": SC["S1"], "Capacity": SC["S2"], "Relapse prevention": SC["S4"], "Upstream prevention": SC["S5"], "Best mix": SC["S3"]}
LEVT = {"Screening": SC_TXT["S1"], "Capacity": SC_TXT["S2"], "Relapse prevention": SC_TXT["S4"], "Upstream prevention": SC_TXT["S5"], "Best mix": SC_TXT["S3"]}
pb = K["pbest"]

fig = plt.figure(figsize=(W2, 6.05))
gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.88, width_ratios=[1.0, 1.06], height_ratios=[0.95, 1.22])

# Panel a
ax = fig.add_subplot(gs[0, 0])
for i, k in enumerate(LEV):
    if i % 2 == 1:
        ax.axhspan(i - 0.44, i + 0.44, color="#F7F8FA", zorder=0)
    lo, md, hi = qv(EQ[k]["PY_averted"] / M)
    ax.plot([lo, hi], [i, i], color=LEVC[k], lw=1.9, solid_capstyle="round", zorder=3)
    ax.plot(md, i, "o", color=LEVC[k], ms=5.4, mec="white", mew=0.65, zorder=4)
    tr_ = ax.get_yaxis_transform()
    ax.text(1.16, i, f"{md:.1f}".replace("-", "−"), ha="right", va="center", fontsize=6.0, fontweight="bold", color=LEVT[k], transform=tr_)
    ax.text(1.20, i, f"{100 * pb[k]:.0f}%", ha="left", va="center", fontsize=6.0, color=INK, transform=tr_)
ax.text(1.16, -0.68, "Median", ha="right", fontsize=5.5, fontweight="bold", color=SUB, transform=ax.get_yaxis_transform())
ax.text(1.20, -0.68, "P(best)", ha="left", fontsize=5.5, fontweight="bold", color=SUB, transform=ax.get_yaxis_transform())
ax.set_yticks(range(5), LEV)
ax.set_ylim(-0.55, 4.55)
ax.invert_yaxis()
ax.axvline(0, color=INK, lw=0.65)
_q7 = np.array([qv(EQ[k_]["PY_averted"] / M) for k_ in LEV])
ax.set_xlim(min(-10.0, np.floor(_q7[:, 0].min() / 10) * 10 - 2), max(30.0, np.ceil(_q7[:, 2].max() / 10) * 10 + 2))
ax.set_xlabel("Person-years averted, 2027–2041 (millions)")
grid(ax, "x")
panel_hdr(ax, "a", f"Equal budget (US$ {K['budget'] / 1e9:.2f} bn/yr)")

# Panel b
ax = fig.add_subplot(gs[0, 1])
top = AL.head(10)
left = np.zeros(len(top))
for k in LEV[:4]:
    ax.barh(range(len(top)), top[k], left=left, color=LEVC[k], height=0.64, label=k, edgecolor="white", lw=0.45)
    left += top[k].values
tr_b = ax.get_yaxis_transform()
for i, r in top.reset_index(drop=True).iterrows():
    ax.text(1.03, i, f"{r.PY_averted / M:.1f}", va="center", ha="left", fontsize=5.9, fontweight="bold" if i == 0 else "normal", transform=tr_b)
ax.text(1.03, -0.82, "PY (M)", fontsize=5.5, fontweight="bold", color=SUB, ha="left", transform=tr_b)
ax.set_yticks(range(len(top)), [f"#{i + 1}" for i in range(len(top))])
ax.set_ylim(-0.6, len(top) - 0.4)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of annual budget (%)")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=5.7, handlelength=1.0, columnspacing=0.9)
panel_hdr(ax, "b", "Top 10 of 35 equal-budget splits")

# Panel c — One-way structural & parameter sensitivity (micro-dodged + distinct markers = zero occlusion)
ax = fig.add_subplot(gs[1, 0])
vs = SENS.variant.tolist()
short = {
    "Base case": "Base case",
    "No history: relapse rate = first-onset rate": "No history (relapse = onset)",
    "Capacity utilisation in 2023 = 0.60": "Utilisation 2023 = 0.60",
    "Capacity utilisation in 2023 = 0.98": "Utilisation 2023 = 0.98",
    "Capacity growth = 0%/yr": "Capacity growth 0%/yr",
    "Capacity growth = 4%/yr": "Capacity growth 4%/yr",
    "Remission in treatment = 0.35": "Remission in treatment 0.35",
    "Relapse RR in maintenance = 0.70": "Relapse RR in care 0.70",
    "Post-remission care outside treatment capacity (h_M = 0)": "Care outside treatment staff",
    "No excess mortality (HR = 1)": "No excess mortality (HR = 1)",
    "Projection rates of 2020–22 interval": "2020–22 projection rates",
    "Screening completion 0.30": "Referral completion 0.30",
}
for r_i in range(len(vs)):
    if r_i == 0:
        ax.axhspan(r_i - 0.46, r_i + 0.46, color="#EAEFF5", zorder=0)
    elif r_i % 2 == 0:
        ax.axhspan(r_i - 0.46, r_i + 0.46, color="#F8F9FB", zorder=0)

MKS = {"S1": "o", "S2": "s", "S3": "D", "S4": "^", "S5": "v"}
for j, k in enumerate(["S1", "S2", "S3", "S4", "S5"]):
    y_off = np.arange(len(vs)) + (j - 2) * 0.135
    ax.scatter(
        SENS[k] / M, y_off, color=SC[k], s=17 if k != "S3" else 19, marker=MKS[k],
        zorder=3 if k != "S3" else 4, label=k, edgecolor="white", lw=0.35,
    )
ax.set_yticks(range(len(vs)), [short.get(v, v) for v in vs], fontsize=5.8)
ax.set_ylim(-0.6, len(vs) - 0.4)
ax.invert_yaxis()
ax.axvline(0, color=INK, lw=0.65)
ax.set_xlim(-32, 142)
ax.set_xlabel("Person-years averted (millions, base case)")
grid(ax, "x")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.16), fontsize=5.8, handletextpad=0.15, columnspacing=0.7)
panel_hdr(ax, "c", "One-at-a-time sensitivity")

# Panel d — PRCC heatmap with clean header spacing and colorbar
ax = fig.add_subplot(gs[1, 1])
PNAME = {
    "p_remT": "Remission in treatment", "p_cont": "Non-remitters continue", "p_maint": "Baseline entry to care",
    "RR_maint": "Relapse RR in care", "dur_T": "Treatment course length", "rate_start": "Start rate (free capacity)",
    "util": "Capacity utilisation 2023", "gH": "Capacity growth / yr", "h_M": "Staff time in care (h_M)",
    "sens": "Screening sensitivity", "spec": "Screening specificity", "dur_M": "Post-remission care length",
    "complete": "Referral completion", "prev_RR": "Onset RR, prevention",
    "onset rate (mean)": "Onset rate", "remission rate (mean)": "Remission rate", "relapse rate (mean)": "Relapse rate",
    "mortality HR": "Mortality rate ratio",
}
pp = PR.head(10)
mat = pp[["S1", "S2", "S3", "S4", "S5"]].values
cm2 = LinearSegmentedColormap.from_list("pr", [NPG["red"], "#FFFFFF", NPG["navy"]])
im_d = ax.imshow(mat, cmap=cm2, vmin=-1, vmax=1, aspect="auto")
for r in range(1, mat.shape[0]):
    ax.axhline(r - 0.5, color="white", lw=0.7)
for c in range(1, mat.shape[1]):
    ax.axvline(c - 0.5, color="white", lw=0.7)
for r in range(mat.shape[0]):
    for c in range(mat.shape[1]):
        v_ = _nz(mat[r, c], 2)
        ax.text(c, r, f"{v_:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.5,
                color="white" if abs(v_) > 0.52 else INK, fontweight="bold" if abs(v_) >= 0.50 else "normal")
ax.set_xticks(range(5), ["S1", "S2", "S3", "S4", "S5"], fontsize=6.0, fontweight="bold")
ax.xaxis.tick_top()
ax.set_yticks(range(len(pp)), [PNAME.get(x_, x_) for x_ in pp.parameter], fontsize=5.8)
ax.tick_params(length=0, pad=3)
for sp in ax.spines.values():
    sp.set_visible(False)
panel_hdr(ax, "d", "Key drivers of benefit (PRCC)", dy_pt=16)

pos_d = ax.get_position()
cax_d = fig.add_axes([pos_d.x0 + 0.04, pos_d.y0 - 0.055, pos_d.width - 0.08, 0.012])
cbd = plt.colorbar(im_d, cax=cax_d, orientation="horizontal", ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
cbd.ax.tick_params(labelsize=5.4, length=1.8, pad=1.5)
cbd.set_ticklabels(["−1.0", "−0.5", "0", "+0.5", "+1.0"])
cbd.set_label("Partial rank correlation (PRCC)", fontsize=5.6, labelpad=2)
cbd.outline.set_visible(False)

save(fig, "Fig7_equal_budget_robustness")
source("Fig7", {
    "a": pd.DataFrame([dict(option=k, lo=qv(EQ[k]["PY_averted"])[0], med=qv(EQ[k]["PY_averted"])[1],
                            hi=qv(EQ[k]["PY_averted"])[2], p_best=pb[k]) for k in LEV]),
    "b": AL.head(10),
    "c": SENS,
    "d": PR,
})

# ============================================================================= Fig 8  Ageing, burden and capacity
PB, PQ = sim["proj_b"], sim["proj_p_q"]
tp = np.asarray(PB["t"])
fig = plt.figure(figsize=(W2, 3.2))
gs8 = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.0, 1.08], wspace=0.58)
axs = [fig.add_subplot(gs8[0]), fig.add_subplot(gs8[1]), fig.add_subplot(gs8[2])]
pos1 = axs[1].get_position()
axs[1].set_position([pos1.x0 + 0.025, pos1.y0, pos1.width - 0.015, pos1.height])

# Panel a — Stacked bars with legend cleanly aligned below
ax = axs[0]
yrs5 = [2025, 2030, 2035, 2040, 2045, 2050]
ix = [list(tp).index(y) for y in yrs5]
symg = np.asarray(PB["sym_g"])[:, 0, :]
bottom = np.zeros(len(yrs5))
for j, ag in enumerate(AGE_LABELS):
    v = symg[ix, j] / M
    ax.bar(range(len(yrs5)), v, bottom=bottom, color=AGEC[ag], width=0.66, label=f"{ag} y", edgecolor="white", lw=0.4)
    bottom += v
tq = np.asarray(PQ["sym"])
tt = list(np.asarray(PQ["t"]))
for i, y in enumerate(yrs5):
    ii = tt.index(y)
    ax.errorbar(i, tq[1, ii] / M, yerr=[[(tq[1, ii] - tq[0, ii]) / M], [(tq[2, ii] - tq[1, ii]) / M]],
                fmt="none", ecolor=INK, capsize=1.6, lw=0.75, zorder=4)
    ax.text(i, tq[2, ii] / M + 7, f"{bottom[i]:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
ax.set_xticks(range(len(yrs5)), ["2025", "'30", "'35", "'40", "'45", "2050"])
ax.set_ylabel("People with CES-D-10 ≥10 (millions)")
ax.set_xlabel("Year")
ax.set_ylim(0, 355)
grid(ax)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.23), fontsize=5.6, handlelength=1.0, columnspacing=0.9)
panel_hdr(ax, "a", "Projected burden, aged ≥45")

# Panel b — Shapley decomposition (expanded xlim so +103% never clips)
ax = axs[1]
rows, labs = [], []
for nm_, dct in (("≥45", sim["decomp_b"]), ("≥65", sim["decomp65_b"])):
    for per in ("2025.5->2035.5", "2025.5->2050.5"):
        rows.append(dct[per][0])
        labs.append(f"{nm_}, '25→'{per[-4:-2]}")
rows = np.array(rows)
c3 = ["#AEB6C2", NPG["salmon"], NPG["navy"]]
for i, r in enumerate(rows):
    pos = neg = 0.0
    for j in range(3):
        v = 100 * r[j] / r[3]
        ax.barh(i, v, left=pos if v >= 0 else neg, color=c3[j], height=0.56, edgecolor="white", lw=0.35)
        if v >= 0:
            pos += v
        else:
            neg += v
    net = 100 * (r[4] - r[3]) / r[3]
    ax.plot(net, i, "D", color=INK, ms=3.8, mec="white", mew=0.4, zorder=5)
    ax.text(pos + 3.5, i, f"{net:+.0f}%", va="center", ha="left", fontsize=5.9, fontweight="bold")
ax.set_yticks(range(len(rows)), labs, fontsize=5.8)
ax.set_ylim(-0.55, len(rows) - 0.45)
ax.invert_yaxis()
ax.axvline(0, color=INK, lw=0.65)
ax.set_xlim(-8, 142)
ax.set_xticks([0, 50, 100])
ax.set_xlabel("Change vs 2025 (%)")
grid(ax, "x")
ax.legend(
    handles=[Patch(color=c, label=l) for c, l in zip(c3, ["Population size", "Age–sex structure", "Prevalence"])] +
            [Line2D([], [], marker="D", ls="", color=INK, ms=3.5, label="Net change")],
    ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.23), handlelength=1.0, columnspacing=0.7, fontsize=5.5,
)
panel_hdr(ax, "b", "Drivers of case growth")

# Panel c — Capacity vs demand (legend below = zero line collisions; clean pointer to unmet demand)
ax = axs[2]
H, Hreq = np.asarray(PB["H"])[:, 0], np.asarray(PB["Hreq"])[:, 0]
S7 = sim["proj_s7_b"]
H7, Hreq7, t7 = np.asarray(S7["H"])[:, 0], np.asarray(S7["Hreq"])[:, 0], np.asarray(S7["t"])
base = H[list(tp).index(2024)]
mm = tp >= 2024
ax.fill_between(tp[mm], H[mm] / base, np.maximum(Hreq[mm], H[mm]) / base, color=SC["S0"], alpha=0.13, lw=0)
ax.plot(tp[mm], H[mm] / base, color=SC["S0"], lw=1.3, label="Capacity, S0")
ax.plot(tp[mm], Hreq[mm] / base, color=SC["S0"], lw=1.1, ls=(0, (3.2, 1.5)), label="Demand + waiting, S0")
m7 = t7 >= 2024
ax.plot(t7[m7], H7[m7] / base, color=SC["S7"], lw=1.35, label="Capacity, S7")
ax.plot(t7[m7], Hreq7[m7] / base, color=SC["S7"], lw=1.15, ls=(0, (3.2, 1.5)), label="Demand + waiting, S7")
ax.annotate(
    "Unmet demand\n(baseline S0)", xy=(2036.5, 1.48), xytext=(2039.5, 2.48),
    fontsize=5.5, color=INK, ha="center", va="center", path_effects=HALO_SM,
    arrowprops=dict(arrowstyle="->", lw=0.65, color="#555555", connectionstyle="arc3,rad=-0.15"),
)
ax.set_ylabel("Index (2024 capacity = 1.0)")
ax.set_xlabel("Year")
ax.set_xlim(2024, 2050)
ax.set_ylim(0.9, 4.05)
ax.set_xticks([2025, 2030, 2035, 2040, 2045, 2050], ["2025", "'30", "'35", "'40", "'45", "2050"])
grid(ax)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.23), fontsize=5.4, handlelength=1.5, columnspacing=0.6)
panel_hdr(ax, "c", "Capacity vs demand")

save(fig, "Fig8_ageing_capacity_2025_2050")
source("Fig8", {
    "a": pd.DataFrame({
        "year": yrs5, **{f"sym_{ag}": symg[ix, j] for j, ag in enumerate(AGE_LABELS)},
        "total_med": tq[1, [tt.index(y) for y in yrs5]],
        "total_lo": tq[0, [tt.index(y) for y in yrs5]],
        "total_hi": tq[2, [tt.index(y) for y in yrs5]],
    }),
    "b": pd.DataFrame([dict(group=l, size=r[0], structure=r[1], prevalence=r[2], start=r[3], end=r[4]) for l, r in zip(labs, rows)]),
    "c": pd.DataFrame({
        "year": tp[mm], "capacity_S0": H[mm] / base, "demand_S0": Hreq[mm] / base,
        "capacity_S7": H7[m7] / base, "demand_S7": Hreq7[m7] / base,
    }),
})

# ============================================================================= Supplementary figures (Nature Medicine style)
# SuppFig 1 — CES-D-10 distribution (high-contrast accessible wave palette)
CD = est["cesd_dist"]
fig, ax = plt.subplots(figsize=(W15, 2.85))
WAVE_PAL = ["#1B365D", "#3C5488", "#00A087", "#4DBBD5", "#E69F00", "#E64B35"]
ax.axvspan(9.5, 30.5, color="#F4F6F9", lw=0, zorder=0)
for w in range(1, 7):
    d = CD[CD.wave == w]
    ax.plot(d.cesd, 100 * d.n / d.n.sum(), color=WAVE_PAL[w - 1], ls=["-", "--", "-.", ":", "--", "-"][w-1], lw=1.15, label=WAVE_LABEL[w])
ax.axvline(9.5, color=INK, lw=0.75, ls="--")
ax.text(10.1, 10.1, "Cut-off (CES-D-10 ≥10)", fontsize=5.9, fontweight="bold", color=INK, va="top")
ax.set_xlim(-0.5, 30.5)
ax.set_ylim(0, 11.2)
ax.set_xlabel("CES-D-10 total score (0–30)")
ax.set_ylabel("Respondents (%, unweighted)")
grid(ax)
ax.legend(ncol=2, loc="upper right", fontsize=6.2, title="CHARLS wave", title_fontsize=5.9)
panel_hdr(ax, "a", "CES-D-10 score distribution by wave")
save(fig, "SuppFig1_CESD_distribution")
source("SuppFig1", {"a": CD})

# SuppFig 2 — Observed transitions by sex and age (shared top legend = zero line overlap)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.85), gridspec_kw=dict(wspace=0.28))
for i, (col, lab) in enumerate((("onset", "Negative → positive"), ("recover", "Positive → negative"))):
    ax = axs[i]
    for sx, ls_ in (("Men", "-"), ("Women", (0, (3.2, 1.5)))):
        for ag in AGE_LABELS:
            d = OT[(OT.sex == sx) & (OT.ageg == ag)]
            ax.plot(range(5), 100 * d[col], color=AGEC[ag], ls=ls_, marker="o", ms=2.6, lw=1.15)
    ax.set_xticks(range(5), INTERVALS)
    ax.set_ylabel(f"{lab} (%)")
    ax.set_xlabel("Adjacent-wave interval")
    grid(ax)
    panel_hdr(ax, "ab"[i], lab)
fig.legend(
    handles=[Line2D([], [], color=AGEC[a], lw=1.5, marker="o", ms=2.8, label=f"Age {a}") for a in AGE_LABELS] +
            [Line2D([], [], color=INK, lw=1.4, ls="-", label="Men (solid)"),
             Line2D([], [], color=INK, lw=1.4, ls=(0, (3.2, 1.5)), label="Women (dashed)")],
    ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.96), fontsize=5.9, columnspacing=1.0, handlelength=1.8,
)
save(fig, "SuppFig2_observed_transitions_by_sex_age")
source("SuppFig2", {
    "a": OT[OT.sex != "Both"][["interval", "sex", "ageg", "n_neg0", "onset"]],
    "b": OT[OT.sex != "Both"][["interval", "sex", "ageg", "n_pos0", "recover"]],
})

# SuppFig 3 — Mortality by depressive symptoms (explicit readable log-scale ticks)
MR = est["mort_rates"]
fig, ax = plt.subplots(figsize=(W15, 2.95))
for si, sx in enumerate(("Men", "Women")):
    for dv, ls_, mk in ((0, (0, (3.2, 1.5)), "o"), (1, "-", "s")):
        d = MR[(MR.sex == sx) & (MR.dep == dv)]
        ax.plot(range(4), 1000 * d.rate, color=SEXC[sx], ls=ls_, marker=mk, ms=3.4, lw=1.25,
                label=f"{sx}, CES-D-10 {'≥10' if dv else '<10'}")
ax.set_yscale("log")
ax.set_ylim(1.1, 80)
ax.set_yticks([1.5, 3, 5, 10, 20, 50], ["1.5", "3", "5", "10", "20", "50"])
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(range(4), AGE_LABELS)
ax.set_xlabel("Age group (years)")
ax.set_ylabel("Deaths per 1,000 person-years (log scale)")
grid(ax)
ax.legend(loc="upper left", fontsize=5.9, labelspacing=0.3)
panel_hdr(ax, "a", f"All-cause mortality (adjusted RR {K['HR'][0]:.2f}, 95% CI {K['HR'][1]:.2f}–{K['HR'][2]:.2f})")
save(fig, "SuppFig3_mortality_by_symptoms")
source("SuppFig3", {"a": MR})

# SuppFig 4 — Calibration by sex and age (zero letter/tick collisions + clear holdout shading)
HB, HP, HOB, HOP = sim["hist_b"], sim["hist_p"], sim["hold_b"], sim["hold_p"]
times = sorted(HB)
xm = np.array([WX[w] for w in range(1, 7)])
fig, axs = plt.subplots(2, 4, figsize=(W2, 4.15), sharey=True, gridspec_kw=dict(hspace=0.48, wspace=0.14))
for si, sx in enumerate(("Men", "Women")):
    for j, ag in enumerate(AGE_LABELS):
        ax = axs[si, j]
        ax.axvspan(2019.0, 2022.8, color="#F3F5F8", lw=0, zorder=0)
        d = PREV[(PREV.sex == sx) & (PREV.ageg == ag)].sort_values("wave")
        mp = np.array([np.percentile(HP[t_]["prev"][:, si, j], [2.5, 97.5]) for t_ in times])
        ax.fill_between(xm, 100 * mp[:, 0], 100 * mp[:, 1], color=SEXC[sx], alpha=0.18, lw=0)
        ax.plot(xm, [100 * HB[t_]["prev"][0, si, j] for t_ in times], color=SEXC[sx], lw=1.2)
        hp = np.array([np.percentile(HOP[t_]["prev"][:, si, j], [2.5, 97.5]) for t_ in times])
        ax.fill_between(xm[3:], 100 * hp[3:, 0], 100 * hp[3:, 1], color="#9AA2AC", alpha=0.22, lw=0)
        ax.plot(xm[3:], [100 * HOB[t_]["prev"][0, si, j] for t_ in times][3:], color="#4A525A", lw=1.0, ls=(0, (3.0, 1.4)))
        ax.errorbar(d.wave.map(WX), 100 * d.p, yerr=[100 * (d.p - d.lo), 100 * (d.hi - d.p)],
                    fmt="o", color=INK, ms=2.4, capsize=1.2, elinewidth=0.65, zorder=5)
        ax.set_xlim(2010.3, 2022.8)
        ax.set_xticks([2011, 2015, 2020], ["2011", "2015", "2020"])
        ax.set_ylim(10, 62)
        grid(ax)
        panel_hdr(ax, "abcdefgh"[si * 4 + j], f"{sx}, {ag}", dy_pt=6.0)
axs[0, 0].set_ylabel("CES-D-10 ≥10 (%)")
axs[1, 0].set_ylabel("CES-D-10 ≥10 (%)")
fig.legend(
    handles=[
        Line2D([], [], color=NPG["navy"], lw=1.4, label="Full model, men (95% UI)"),
        Line2D([], [], color=NPG["red"], lw=1.4, label="Full model, women (95% UI)"),
        Line2D([], [], color="#4A525A", lw=1.1, ls=(0, (3.0, 1.4)), label="Holdout model (fit ≤2018)"),
        Line2D([], [], marker="o", ls="", color=INK, ms=3.2, label="CHARLS, weighted (95% CI)"),
    ],
    ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.955), fontsize=5.8, columnspacing=1.0,
)
save(fig, "SuppFig4_calibration_by_sex_age")
source("SuppFig4", {"abcdefgh"[i]: g for i, (_, g) in enumerate(CAL.groupby(["sex", "ageg"], sort=False))})

# SuppFig 5 — Care cascade by subgroup (legend moved above plot = zero bar collision)
CAS = est["cascade_w6"]
fig, ax = plt.subplots(figsize=(5.35, 3.65))
y = np.arange(len(CAS))
for sep_y in (0.5, 2.5, 6.5):
    ax.axhline(sep_y, color="#E2E6EC", lw=0.6, ls="--", zorder=0)
ax.barh(y - 0.19, 100 * CAS.dx, 0.36, color=NPG["navy"],
        xerr=[100 * (CAS.dx - CAS.dx_lo), 100 * (CAS.dx_hi - CAS.dx)],
        error_kw=dict(lw=0.65, capsize=1.4, ecolor=INK), label="Ever diagnosed")
ax.barh(y + 0.19, 100 * CAS.rx, 0.36, color=NPG["red"],
        xerr=[100 * (CAS.rx - CAS.rx_lo), 100 * (CAS.rx_hi - CAS.rx)],
        error_kw=dict(lw=0.65, capsize=1.4, ecolor=INK), label="Currently treated")
ax.set_yticks(y, [f"{g} (n = {n:,})" for g, n in zip(CAS.group, CAS.n)], fontsize=5.9)
ax.set_ylim(-0.55, len(CAS) - 0.45)
ax.invert_yaxis()
ax.set_xlim(0, 12.2)
ax.set_xlabel("Among respondents with CES-D-10 ≥10, 2021–23 (%, weighted)")
grid(ax, "x")
ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=5.9, handlelength=1.2)
panel_hdr(ax, "a", "Care cascade by subgroup, 2021–23", dy_pt=14)
save(fig, "SuppFig5_cascade_by_subgroup")
source("SuppFig5", {"a": CAS})

# SuppFig 6 — Severe symptoms and mean score (explicit dual-axis legend added)
fig, ax = plt.subplots(figsize=(W15, 2.85))
xx6 = np.arange(6)
ax.bar(xx6, 100 * T1.dep20_p.values, width=0.52, color=NPG["brown"], alpha=0.88, edgecolor="white", lw=0.4)
ax.errorbar(xx6, 100 * T1.dep20_p.values, yerr=[100 * (T1.dep20_p - T1.dep20_lo), 100 * (T1.dep20_hi - T1.dep20_p)],
            fmt="none", ecolor=INK, capsize=1.6, lw=0.7)
ax2 = ax.twinx()
ax2.plot(xx6, T1.cesd_mean.values, color=NPG["navy"], marker="s", ms=3.2, lw=1.25)
ax2.set_ylim(0, 11.8)
ax2.set_ylabel("Mean CES-D-10 score", color=NPG["navy"])
ax2.tick_params(axis="y", colors=NPG["navy"])
ax2.spines["right"].set_visible(True)
ax2.spines["right"].set_color(NPG["navy"])
ax.set_ylim(0, 11.8)
ax.set_xticks(xx6, WT)
ax.set_xlabel("CHARLS wave")
ax.set_ylabel("CES-D-10 ≥20, weighted (%)", color=NPG["brown"])
ax.tick_params(axis="y", colors=NPG["brown"])
grid(ax)
ax.legend(
    handles=[
        Patch(facecolor=NPG["brown"], alpha=0.88, label="CES-D-10 ≥20, weighted % (bars, 95% CI)"),
        Line2D([], [], color=NPG["navy"], marker="s", ms=3.2, lw=1.25, label="Mean CES-D-10 score (line)"),
    ],
    loc="upper right", fontsize=5.7, borderaxespad=0.3,
)
panel_hdr(ax, "a", "Severe symptoms (CES-D-10 ≥20) and mean score")
save(fig, "SuppFig6_severe_symptoms_mean_score")
source("SuppFig6", {"a": T1.reset_index()[["wave", "dep20_p", "dep20_lo", "dep20_hi", "cesd_mean", "cesd_sd"]]})

# SuppFig 7 — Cost–effect PSA plane (legend placed outside cloud = zero scatter overlap)
fig, (ax, axc) = plt.subplots(1, 2, figsize=(W2 - 0.13, 3.35), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.28))
S7_YLIM = (8.0, 124.0)  # US$ bn
for cpy, ls_, ltxt in WTP_USD:
    xm_ = min(172.0, 0.95 * S7_YLIM[1] * 1e9 / M / cpy)
    xs = np.linspace(S7_YLIM[0] * 1e9 / M / cpy, xm_, 40)
    ax.plot(xs, xs * M * cpy / 1e9, color="#C2C8D0", lw=0.7, ls=ls_, zorder=1)
    ax.text(xm_ + 2, xm_ * M * cpy / 1e9, ltxt, fontsize=5.4, color=SUB, ha="left", va="center", path_effects=HALO_SM)

ce = []
for k in ORDER:
    ax.scatter(OP[k]["PY_averted"][:400] / M, OP[k]["cost_total"][:400] / 1e9, s=4.5, alpha=0.32, color=SC[k], edgecolor="none", zorder=2)
    ax.scatter(np.median(OP[k]["PY_averted"]) / M, np.median(OP[k]["cost_total"]) / 1e9, s=34, color=SC[k],
               edgecolor="white", lw=0.8, label=f"{k}  {SLAB[k]}", zorder=5)
    ce.append(pd.DataFrame(dict(scenario=k, PY_averted=OP[k]["PY_averted"], cost_total=OP[k]["cost_total"])))
ax.axvline(0, color=INK, lw=0.65)
ax.set_xlim(-90, 180)
ax.set_ylim(*S7_YLIM)
ax.set_xlabel("Person-years averted, 2027–2041 (millions)")
ax.set_ylabel("Incremental cost, 2027–2041 (US$ billion)")
grid(ax, "both")
fig.legend(*ax.get_legend_handles_labels(), ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.965), fontsize=5.8,
           markerscale=0.9, columnspacing=0.9, handletextpad=0.3)
panel_hdr(ax, "a", "Cost–effect plane (400 PSA draws per scenario)")

ceac_rows = []
for k in ORDER:
    cv = econ.ceac(OP[k])
    axc.plot(econ.WTP_GRID, cv, color=SC[k], ls=SLS[k], lw=1.3)
    ceac_rows.append(pd.DataFrame(dict(scenario=k, wtp_usd=econ.WTP_GRID, p_cost_effective=cv)))
for w in econ.WTP:
    axc.axvline(w, color="#B2B8C2", lw=0.6, ls=(0, (2, 2)), zorder=0)
    axc.text(w, 1.03, f"${w / 1000:.0f}k", ha="center", va="bottom", fontsize=5.4, color=SUB)
axc.set_xscale("log")
axc.set_xlim(econ.WTP_GRID[0], econ.WTP_GRID[-1])
axc.set_ylim(0, 1.0)
axc.set_xlabel("Willingness to pay (US$ per person-year averted)")
axc.set_ylabel("Probability cost-effective")
grid(axc, "y")
panel_hdr(axc, "b", "Cost-effectiveness acceptability curves", dy_pt=12)
save(fig, "SuppFig7_cost_effect_PSA")
source("SuppFig7", {"a": pd.concat(ce), "b": pd.concat(ceac_rows)})

# SuppFig 8 — All 35 equal-budget splits (1-indexed ranks + zero-benefit line)
fig, (ax, benefit_ax) = plt.subplots(2, 1, sharex=True, figsize=(W2, 3.55),
                                     gridspec_kw=dict(height_ratios=[1.05, 1], hspace=0.18))
ranks = np.arange(1, len(AL) + 1)
bottom = np.zeros(len(AL))
for k in LEV[:4]:
    ax.bar(ranks, AL[k], bottom=bottom, color=LEVC[k], width=0.84, label=k)
    bottom += AL[k].values
ax.set_ylim(0, 100)
ax.set_yticks([0, 50, 100])
ax.set_ylabel("Budget share (%)")
ax.tick_params(axis="x", length=0)
benefit_ax.axhline(0, color=SUB, lw=0.6, ls="--")
benefit_ax.plot(ranks, AL.PY_averted / M, "o-", color=INK, ms=3, mec="white", mew=0.4, lw=1)
benefit_ax.set_ylabel("Person-years averted (millions)")
benefit_ax.set_xlim(0.3, len(AL) + 0.7)
benefit_ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35])
benefit_ax.set_xlabel("Budget allocation rank")
grid(benefit_ax)
ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(-0.01, 1.02), fontsize=6)
panel_hdr(ax, "a", "All 35 equal-budget allocations (25% steps, base case)", dy_pt=20)
save(fig, "SuppFig8_budget_allocations_all")
source("SuppFig8", {"a": AL})

# SuppFig 9 — Waiting list and capacity utilisation (clean integer years + non-overlapping legends)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(wspace=0.30))
ax = axs[0]
for k in ["S0", "S1", "S2", "S3"]:
    q_ = np.asarray(RQ[k]["W"])
    ax.fill_between(t[m], q_[0][m] / M, q_[2][m] / M, color=SC[k], alpha=0.10, lw=0)
    ax.plot(t[m], q_[1][m] / M, color=SC[k], ls=SLS[k], lw=1.25, label=f"{k}  {SLAB[k]}")
ax.axvline(2027, color="#8C959F", lw=0.6, ls=":")
ax.set_xlim(2023, 2041)
ax.set_ylim(0, 62)
ax.set_xticks([2023, 2027, 2031, 2036, 2041])
ax.set_xlabel("Year")
ax.set_ylabel("Waiting for treatment (millions)")
grid(ax)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.23), fontsize=5.8, handlelength=1.4)
panel_hdr(ax, "a", "Waiting list (median and 95% UI)")

ax = axs[1]
for k in ["S0", "S1", "S3", "S4", "S7"]:
    u = np.asarray(RQ[k]["used"])[1][m] / np.asarray(RQ[k]["H"])[1][m]
    ax.plot(t[m], 100 * u, color=SC[k], ls=SLS[k], lw=1.3, label=f"{k}  {SLAB[k]}")
ax.axvline(2027, color="#8C959F", lw=0.6, ls=":")
ax.set_xlim(2023, 2041)
ax.set_ylim(90, 101.2)
ax.set_xticks([2023, 2027, 2031, 2036, 2041])
ax.set_xlabel("Year")
ax.set_ylabel("Capacity in use (%, median)")
ax.text(2034.5, 100.35, "S1, S4, S7 at 100%", fontsize=5.4, color=SUB, ha="center")
grid(ax)
# Lower-right region (2031–2041, 90.5–96.5%) is completely empty!
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.23), fontsize=5.8, handlelength=1.4)
panel_hdr(ax, "b", "Treatment capacity utilisation")

save(fig, "SuppFig9_waiting_utilisation")
source("SuppFig9", {
    "a": pd.DataFrame({"year": t[m], **{f"W_{k}_med": np.asarray(RQ[k]["W"])[1][m] for k in ["S0", "S1", "S2", "S3"]}}),
    "b": pd.DataFrame({"year": t[m], **{f"util_{k}": np.asarray(RQ[k]["used"])[1][m] / np.asarray(RQ[k]["H"])[1][m] for k in ["S0", "S1", "S3", "S4", "S7"]}}),
})

# ============================================================================= Supplementary Table 10 + Master Excel Workbook
def _fmt_signed(v, k=1):
    rv = _nz(v, k)
    return "0.0" if rv == 0 else f"{rv:+.{k}f}".replace("-", "−")


st10 = HM.copy()
st10["cell"] = [f"{_fmt_signed(a)} ({_fmt_signed(b)} to {_fmt_signed(c)})"
                for a, b, c in zip(st10.pct_median, st10.pct_lo, st10.pct_hi)]
wide = st10.pivot_table(index=["scenario", "label"], columns=["indicator", "years_after_start"], values="cell", aggfunc="first")
wide = wide[[c for kk_, *_r in IND for c in wide.columns if c[0] == IND_FULL[kk_]]]
wide.columns = [f"{a}: {b} y" for a, b in wide.columns]
wide = wide.reset_index().rename(columns={"scenario": "Scenario", "label": "Description"})
wide.to_csv(TAB_S / "SuppTable10_pct_change_heatmap.csv", index=False, encoding="utf-8-sig")

lines = [
    "# Supplementary Table 10 | Percentage change versus baseline at 5, 10 and 15 years after the 2027 start, median (95% UI)", "",
    "Paired comparison over 1,000 PSA draws; indicator definitions as in Fig. 5. Years: 5 = 2031, 10 = 2036, 15 = 2041.", "",
]
for kk, *_r in IND:
    lab = IND_FULL[kk]
    sub = st10[st10.indicator == lab]
    lines += [f"## {lab}", "", "| Scenario | 5 y | 10 y | 15 y |", "|---|---|---|---|"]
    for k in ORDER:
        r = sub[sub.scenario == k].sort_values("year")
        lines.append(f"| {k} {SLAB[k]} | " + " | ".join(r.cell) + " |")
    lines.append("")
(TAB_S / "SuppTable10_pct_change_heatmap.md").write_text("\n".join(lines), encoding="utf-8")

# Rebuild All_tables_SDM_depression_CHARLS.xlsx with ALL 3 Main Tables + ALL 11 Supplementary Tables (Nature Medicine styled)
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

wb = Workbook()
wb.remove(wb.active)

f_title = Font(name="Helvetica", size=10, bold=True, color="111111")
f_note = Font(name="Helvetica", size=8.5, italic=True, color="444444")
f_hdr = Font(name="Helvetica", size=9, bold=True, color="111111")
f_body = Font(name="Helvetica", size=8.5, color="1A1A1A")
fill_hdr = PatternFill("solid", fgColor="E9EDF2")
b_top = Side(style="medium", color="111111")
b_mid = Side(style="thin", color="222222")
b_bot = Side(style="medium", color="111111")


def _add_styled_sheet(sheet_name, csv_path, title, note):
    ws = wb.create_sheet(title=sheet_name[:31])
    df = pd.read_csv(csv_path, dtype=str).fillna("—")
    ws.cell(row=1, column=1, value=title).font = f_title
    ws.cell(row=2, column=1, value=note).font = f_note
    for c_i, col in enumerate(df.columns, 1):
        cell = ws.cell(row=4, column=c_i, value=col)
        cell.font = f_hdr
        cell.fill = fill_hdr
        cell.border = Border(top=b_top, bottom=b_mid)
        cell.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center", wrap_text=True)
    for r_i, row in enumerate(df.itertuples(index=False), 5):
        is_last = r_i == 4 + len(df)
        for c_i, val in enumerate(row, 1):
            cell = ws.cell(row=r_i, column=c_i, value=val)
            cell.font = f_body
            cell.alignment = Alignment(horizontal="left" if c_i == 1 else "center", vertical="center")
            if is_last:
                cell.border = Border(bottom=b_bot)
    ws.freeze_panes = "B5"
    ws.sheet_view.showGridLines = False
    ws.auto_filter.ref = f"A4:{get_column_letter(ws.max_column)}{ws.max_row}"
    widths = []
    for i, col in enumerate(df.columns, 1):
        longest = max([len(col)] + [len(v) for v in df[col]])
        width = min(max(longest + 3, 12), 42)
        ws.column_dimensions[get_column_letter(i)].width = width
        widths.append(width)
    for i in (1, 2):
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(widths))
        ws.cell(i, 1).alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[i].height = 16 * max(1, len(textwrap.wrap(ws.cell(i, 1).value, max(15, int(sum(widths)*0.85)))))
    for row in ws.iter_rows(min_row=4):
        lines = 1
        for cell, width in zip(row, widths):
            rendered = str(cell.value)
            lines = max(lines, len(textwrap.wrap(rendered, max(8, int(width * 0.85)))))
            cell.alignment = Alignment(horizontal="left" if cell.column == 1 or len(rendered) > 45 else "center",
                                       vertical="center", wrap_text=True)
        ws.row_dimensions[row[0].row].height = max(22, 15 * lines + 4)
    ws.print_title_rows = "1:4"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 2 if len(widths) > 14 else 1
    ws.page_setup.fitToHeight = 0


t_meta = {r["file"]: r for r in csv.DictReader((TAB_MAIN / "table_titles_notes.csv").open(encoding="utf-8-sig"))}
for csv_p in sorted(TAB_MAIN.glob("Table*.csv")):
    m_ = t_meta[csv_p.stem]
    _add_styled_sheet(csv_p.stem.split("_")[0], csv_p, m_["title"], m_["note"])


def _md_meta(md_path):
    txt = md_path.read_text(encoding="utf-8").splitlines()
    t_ = txt[0].lstrip("# ").strip() if txt else md_path.stem
    n_ = txt[2].strip() if len(txt) > 2 else ""
    return t_, n_


supp_order = [
    "SuppTable1_variable_mapping", "SuppTable2_parameters", "SuppTable3_observed_transitions",
    "SuppTable4_cascade_belief", "SuppTable5_calibration_validation", "SuppTable6_projection_2025_2050",
    "SuppTable6b_decomposition", "SuppTable7_budget_allocations", "SuppTable8_sensitivity",
    "SuppTable9_CTMC_coefficients", "SuppTable10_pct_change_heatmap",
]
for stem in supp_order:
    cp = TAB_S / f"{stem}.csv"
    mp = TAB_S / f"{stem}.md"
    if cp.exists():
        t_, n_ = _md_meta(mp) if mp.exists() else (stem, "")
        _add_styled_sheet(stem.split("_")[0], cp, t_, n_)

wb.save(TAB_S / "All_tables_SDM_depression_CHARLS.xlsx")
