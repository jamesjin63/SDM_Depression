"""Cost-effectiveness summaries from paired PSA draws (single definition used by tables, figures and text).

ICER  = mean incremental cost / mean person-years averted (ratio of means; Briggs, Claxton & Sculpher 2006).
        If mean person-years averted <= 0 and mean cost > 0 the scenario is "Dominated" (returned as +inf).
P(CE) = share of draws with positive net monetary benefit, lambda * PY_averted - cost > 0
        (cost-effectiveness acceptability curve, CEAC). Works for draws with negative effects.
"""
import numpy as np

WTP = (1000.0, 3000.0, 15000.0)          # US$ per person-year averted; 15,000 ≈ 1× China GDP per capita
WTP_GRID = np.geomspace(100.0, 100000.0, 121)


def icer(o):
    mc, me = float(np.mean(o["cost_total"])), float(np.mean(o["PY_averted"]))
    if me <= 0:
        return np.inf if mc > 0 else np.nan
    return mc / me


def p_ce(o, lam):
    return float(np.mean(lam * np.asarray(o["PY_averted"]) - np.asarray(o["cost_total"]) > 0))


def ceac(o, grid=WTP_GRID):
    return np.array([p_ce(o, lam) for lam in grid])


def fmt_icer(o, prefix=""):
    v = icer(o)
    return "Dominated" if np.isinf(v) else f"{prefix}{v:,.0f}"


def fmt_pce(o):
    return " / ".join(f"{100 * p_ce(o, w):.0f}%" for w in WTP)
