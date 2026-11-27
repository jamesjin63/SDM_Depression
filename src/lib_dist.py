"""Evidence-based parameter distributions.
Single source of truth for external parameter base values and PSA sampling (Beta / LogNormal / Gamma / TruncNorm),
including joint constraints:
  1. Two-step screening: sens (joint) <= sens_step1 in every PSA draw;
  2. Linked post-remission follow-up frequency: optional co-movement of h_M and c_maint.
"""
import numpy as np
from scipy.stats import beta as _beta, gamma as _gamma, lognorm as _lognorm, truncnorm as _truncnorm

DIST_SPECS = {
    "p_remT": dict(**{'dist': 'beta', 'a': 33.0507, 'b': 49.576}, base=0.4, q025=0.29759, q975=0.507, tier='①/②', unit='probability', source='Kok 2012 (51 RCTs in older adults); Nelson 2008; Tam 2013 (42/105); IRL-GRey; STAR*D'),
    "RR_maint": dict(**{'dist': 'lognorm', 'mu': -0.69315, 'sigma': 0.15525}, base=0.50606, q025=0.36882, q975=0.67783, tier='①', unit='rate ratio', source='Kato 2021 (40 trials, RR 0.50); Geddes 2003 (31 trials); ANTLER 2021 (HR 0.485); Cochrane review in older adults 2016 (0.67)'),
    "prev_RR": dict(**{'dist': 'lognorm', 'mu': -0.19845, 'sigma': 0.07428}, base=0.82227, q025=0.7089, q975=0.94852, tier='①/④', unit='rate ratio', source='CHARLS social participation at ages 65+ (IRR 0.816, 0.742-0.896); Schuch 2018 physical activity (OR 0.79); van Zoonen 2014 (IRR 0.79)'),
    "p_cont": dict(**{'dist': 'beta', 'a': 13.5209, 'b': 16.5255}, base=0.45, q025=0.27949, q975=0.62682, tier='②/④', unit='probability', source='CHARLS between-wave treatment retention (37.5%); Beijing insurance cohort (Lv 2016); STAR*D treatment continuation (62%)'),
    "p_maint": dict(**{'dist': 'beta', 'a': 7.6027, 'b': 17.7397}, base=0.3, q025=0.14193, q975=0.48793, tier='④/②', unit='probability', source='CHARLS treatment after remission (8/25); CMHS (Lu 2021, lower bound 14.3%); six-month outpatient refill rate (upper bound about 48%)'),
    "sens_step1": dict(**{'dist': 'beta', 'a': 211.4248, 'b': 18.3848}, base=0.92, q025=0.88171, q975=0.95139, tier='①', unit='probability', source='Levis 2020 JAMA IPD meta-analysis (44 studies, 10,627 participants; PHQ-2 >=2): 0.92 (0.88-0.95)'),
    "spec": dict(**{'dist': 'beta', 'a': 463.8876, 'b': 228.482}, base=0.67, q025=0.63455, q975=0.70452, tier='①', unit='probability', source='Levis 2020 JAMA IPD Meta (PHQ-2≥2): 0.67 (0.63–0.70)'),
    "sens": dict(**{'dist': 'beta', 'a': 185.1626, 'b': 40.6455}, base=0.82, q025=0.76742, q975=0.86722, tier='①', unit='probability', source='Levis 2020 JAMA IPD meta-analysis (PHQ-2 >=2 followed by PHQ-9 >=10): 0.82 (0.76-0.86)'),
    "complete": dict(**{'dist': 'beta', 'a': 7.2975, 'b': 8.9192}, base=0.45, q025=0.22434, q975=0.68734, tier='③/④', unit='probability', source='CHARLS wave 6 (43.1% endorsed seeking care); PRISM-E external referral (49%) and integrated care (71%); community referrals in China (20-35%)'),
    "dur_T": dict(**{'dist': 'gamma', 'k': 27.4923, 'theta': 0.07638}, base=2.1, q025=1.38966, q975=2.95466, tier='③', unit='months', source='Chinese mental disorder treatment guidelines (2020), Table 5-4: acute treatment 6-12 weeks, treated as a 95% range'),
    "dur_M": dict(**{'dist': 'gamma', 'k': 24.6016, 'theta': 0.25202}, base=6.2, q025=3.9967, q975=8.87928, tier='③', unit='months', source='Chinese mental disorder treatment guidelines (2020), Table 5-4: consolidation 4-9 months; Hangzhou collaborative care protocol: 8 months'),
    "rate_start": dict(**{'dist': 'gamma', 'k': 9.0263, 'theta': 0.11633}, base=1.05, q025=0.48078, q975=1.83775, tier='⑤', unit='per month', source='Assumed administrative and first-visit delay of 0.5-2 months (38-84% starting in one month)'),
    "h_M": dict(**{'dist': 'beta', 'a': 8.9874, 'b': 28.4602}, base=0.24, q025=0.11937, q975=0.38688, tier='③', unit='units per person-month', source='Visit frequency in Chinese treatment guidelines (2020): every 1-2 weeks in acute care and 1-3 months in stable care; Hangzhou and Reynolds follow-up protocols'),
    "util": dict(**{'dist': 'beta', 'a': 22.9571, 'b': 4.3728}, base=0.84, q025=0.68412, q975=0.94921, tier='④/⑤', unit='fraction', source='China Health Statistics Yearbook: psychiatric bed occupancy 89.7%, 4.7 outpatient visits and 10.3 inpatient bed-days per physician per day; urban-rural differences'),
    "gH": dict(**{'dist': 'truncnorm', 'mu': 0.022, 'sigma': 0.011, 'low': 0.0, 'high': 0.08}, base=0.02261, q025=0.0036, q975=0.04367, tier='④/⑤', unit='per year', source='Assumed net capacity growth after workforce training expansion and competing demands; historical gross growth 5.0-10.7%'),
    "c_screen": dict(**{'dist': 'gamma', 'k': 10.6711, 'theta': 1.87422}, base=20.0, q025=9.85976, q975=33.66585, tier='③', unit='CNY per person screened', source='Yunnan 2024 service tariff 311501001 (CNY 15-20); Jiangsu tariff (CNY 39); community screening delivery costs'),
    "c_review": dict(**{'dist': 'gamma', 'k': 16.0, 'theta': 7.5}, base=120.0, q025=68.59037, q975=185.55164, tier='③', unit='CNY per review', source='Futian older-adult mental health programme: CNY 120 per assessment; CV 25%'),
    "c_unit": dict(**{'dist': 'gamma', 'k': 16.0, 'theta': 25.0}, base=400.0, q025=228.63456, q975=618.50547, tier='③', unit='CNY per treatment unit-month', source='Hunan psychotherapy fee (CNY 98 per 40 minutes, four visits); public-sector mental health staff cost equivalent CNY 350-450 monthly; CV 25%'),
    "c_drug": dict(**{'dist': 'gamma', 'k': 33.3719, 'theta': 0.83903}, base=28.0, q025=19.31796, q975=38.26796, tier='③', unit='CNY per treated month', source='Chongqing procurement alliance 2025: sertraline 50 mg (CNY 23.7-29.0 per 30 tablets), escitalopram 5-10 mg (CNY 21.3-36.1); dose adjustment'),
    "c_maint": dict(**{'dist': 'gamma', 'k': 16.0, 'theta': 6.5625}, base=105.0, q025=60.01657, q975=162.35769, tier='③', unit='CNY per person-month', source='Futian follow-up fee CNY 100 per visit at 0.75 visits monthly plus CNY 28 medication'),
    "c_prev": dict(**{'dist': 'gamma', 'k': 16.0, 'theta': 21.875}, base=350.0, q025=200.05524, q975=541.19229, tier='③', unit='CNY per participant-year', source='Futian self-management groups: CNY 500 per session, 15 participants and 8-12 sessions annually; CV 25%'),
}


def base_values():
    """Deterministic base-case parameter dictionary (means)."""
    return {k: v["base"] for k, v in DIST_SPECS.items()}


def sample_psa(rng, n, link_maint_cost=False):
    """Draw n PSA parameter vectors with joint logical constraints enforced."""
    out = {}
    for k, sp in DIST_SPECS.items():
        u = rng.uniform(0.0, 1.0, size=n)
        kind = sp["dist"]
        if kind == "beta":
            out[k] = _beta.ppf(u, sp["a"], sp["b"])
        elif kind == "lognorm":
            out[k] = _lognorm.ppf(u, sp["sigma"], scale=np.exp(sp["mu"]))
        elif kind == "gamma":
            out[k] = _gamma.ppf(u, sp["k"], scale=sp["theta"])
        elif kind == "truncnorm":
            a = (sp["low"] - sp["mu"]) / sp["sigma"]
            b = (sp["high"] - sp["mu"]) / sp["sigma"]
            out[k] = _truncnorm.ppf(u, a, b, loc=sp["mu"], scale=sp["sigma"])
    # Joint constraint 1: two-step sequential sensitivity cannot exceed step-1 sensitivity
    out["sens"] = np.minimum(out["sens"], out["sens_step1"] * 0.98)
    # Optional Joint constraint 2: derive c_maint from follow-up intensity (h_M * 3.0 visits/mo) + c_drug
    if link_maint_cost:
        visit_fee = _gamma.ppf(rng.uniform(0.0, 1.0, size=n), 16.0, scale=6.25)  # mean 100 CNY/visit, CV=25%
        out["c_maint"] = (out["h_M"] * 3.0) * visit_fee + out["c_drug"]
    return out
