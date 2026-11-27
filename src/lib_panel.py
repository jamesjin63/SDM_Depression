"""CHARLS 2011–2023 person-wave panel for depressive symptoms (CES-D-10), cascade, covariates, deaths.

build_panel() returns (panel, audit) and caches to work/panel.pkl.
Waves: 1=2011, 2=2013, 3=2015, 4=2018, 5=2020, 6=2021–2023 (W6, one record per person via res_wave).
"""
from pathlib import Path


import numpy as np
import pandas as pd

from settings import DATA as D, WORK
WAVE_YEAR = {1: 2011, 2: 2013, 3: 2015, 4: 2018, 5: 2020, 6: 2022}
WAVE_LABEL = {1: "2011", 2: "2013", 3: "2015", 4: "2018", 5: "2020", 6: "2021–23"}
AGE_BREAKS, AGE_LABELS = [45, 55, 65, 75, 200], ["45–54", "55–64", "65–74", "≥75"]
# CES-D-10 items in questionnaire order; items 5 (hopeful) and 8 (happy) reverse-scored
ITEMS = {
    1: ("CHARLS2011/raw_dta/health_status_and_functioning.dta", [f"dc{i:03d}" for i in range(9, 19)]),
    2: ("CHARLS2013/raw_dta/Health_Status_and_Functioning.dta", [f"dc{i:03d}" for i in range(9, 19)]),
    3: ("CHARLS2015/raw_dta/Health_Status_and_Functioning.dta", [f"dc{i:03d}" for i in range(9, 19)]),
    4: ("CHARLS2018/raw_dta/Cognition.dta", [f"dc{i:03d}" for i in range(9, 19)]),
    5: ("CHARLS2020/raw_dta/Health_Status_and_Functioning.dta", [f"dc{i:03d}" for i in range(16, 26)]),
    6: (None, [f"dc{i:03d}" for i in range(51, 61)]),
}
REV = (4, 7)


def rd(p, cols=None):
    return pd.read_stata(D / p, columns=cols, convert_categoricals=False, preserve_dtypes=False)


def id12(s):
    s = s.astype(str)
    return s.where(s.str.len() == 12, s.str[:9] + "0" + s.str[9:])


def score(df, cols):
    x = df[cols].apply(pd.to_numeric, errors="coerce")
    x = x.where((x >= 1) & (x <= 4)) - 1
    for k in REV:
        x[cols[k]] = 3 - x[cols[k]]
    n = x.notna().sum(1)
    return (x.sum(1, min_count=1) * 10 / n).where(n >= 8), n


def w6_concat(fname, cols, si):
    parts = []
    for y in (2021, 2022, 2023):
        t = rd(f"CHARLS2026/raw_dta/{y}/{fname}", ["ID"] + cols)
        t["fy"] = y
        parts.append(t)
    t = pd.concat(parts).merge(si[["ID", "res_wave"]], on="ID")
    return t[t.fy == t.res_wave].drop_duplicates("ID").drop(columns=["fy", "res_wave"])


def build_panel(force=False):
    cache = WORK / "panel.pkl"
    if cache.exists() and not force:
        return pd.read_pickle(cache), pd.read_json(WORK / "audit.json", typ="series").to_dict()
    audit = {}
    si6 = rd("CHARLS2026/raw_dta/2023/Sample_Infor.dta")
    si5 = rd("CHARLS2020/raw_dta/Sample_Infor.dta")
    hcols = ["ID", "rabyear", "ragender", "raeduc_c"] + [f"r{w}{v}" for w in range(1, 5) for v in (
        "wtresp", "psyche", "rxpsych", "iwy", "iwm", "iwstat", "cesd10", "agey", "mstat", "adlab_c", "socwk",
        "hibpe", "diabe", "cancre", "lunge", "hearte", "stroke", "arthre", "livere", "kidneye", "digeste",
        "asthmae", "memrye", "dyslipe")] + [f"h{w}rural" for w in range(1, 5)]
    H = rd("CHARLS_harmonized/H_CHARLS_D_Data.dta", hcols)
    H["ID"] = id12(H.ID)
    H = H.set_index("ID")

    rows = []
    for w, (path, cols) in ITEMS.items():
        if w == 6:
            df = w6_concat("Cognition_Depression.dta", cols, si6)
        else:
            df = rd(path, ["ID"] + cols)
        df["ID"] = id12(df.ID)
        df = df.drop_duplicates("ID")
        df["cesd"], df["n_items"] = score(df, cols)
        df["wave"] = w
        rows.append(df[["ID", "wave", "cesd", "n_items"]])
    P = pd.concat(rows, ignore_index=True)

    # interview dates
    dates = []
    for w in range(1, 5):
        t = H[[f"r{w}iwy", f"r{w}iwm"]].dropna().reset_index()
        t.columns = ["ID", "iy", "im"]
        t["wave"] = w
        dates.append(t)
    for w, si in ((5, si5), (6, si6)):
        t = si[["ID", "iyear", "imonth"]].copy()
        t.columns = ["ID", "iy", "im"]
        t["wave"] = w
        dates.append(t)
    dt = pd.concat(dates)
    dt["iy"] = pd.to_numeric(dt.iy, errors="coerce")
    dt["im"] = pd.to_numeric(dt.im, errors="coerce").fillna(7)
    dt["t"] = dt.iy + (dt.im - 0.5) / 12
    P = P.merge(dt[["ID", "wave", "t"]], on=["ID", "wave"], how="left")
    audit["missing_interview_date_filled"] = int(P.t.isna().sum())
    P["t"] = P.t.fillna(P.wave.map(WAVE_YEAR) + 0.55)

    # birth year and sex
    by = H.rabyear
    by = by.combine_first(rd("CHARLS2020/raw_dta/Demographic_Background.dta", ["ID", "zrbirthyear"]).set_index("ID").zrbirthyear)
    b6 = w6_concat("Demographics.dta", ["ba004_1"], si6).set_index("ID").ba004_1
    by = by.combine_first(b6.where(b6 > 1900))
    by = pd.to_numeric(by, errors="coerce")
    P["t"] = P.t.astype(float)
    P["age"] = np.floor(P.t - P.ID.map(by).astype(float))
    P["sex"] = P.ID.map(H.ragender).map({1: "Men", 2: "Women"})
    P["ageg"] = pd.cut(P.age, AGE_BREAKS, right=False, labels=AGE_LABELS)

    # weights
    wt = {w: H[f"r{w}wtresp"] for w in range(1, 5)}
    wt[5] = rd("CHARLS2020/raw_dta/Weights.dta", ["ID", "INDV_weight_ad2"]).set_index("ID").INDV_weight_ad2
    wt[6] = rd("CHARLS2026/raw_dta/2023/Weights.dta", ["ID", "INDV_weight_post2"]).set_index("ID").INDV_weight_post2
    P["w"] = np.nan
    for w in wt:
        m = P.wave == w
        P.loc[m, "w"] = P.loc[m, "ID"].map(wt[w])

    # rural (first observed), education, baseline-ish covariates carried from harmonized
    rural = H[[f"h{w}rural" for w in range(1, 5)]].bfill(axis=1).iloc[:, 0]
    P["rural"] = P.ID.map(rural)
    P["educ"] = P.ID.map(H.raeduc_c)
    conds = ["hibpe", "diabe", "cancre", "lunge", "hearte", "stroke", "arthre", "livere", "kidneye", "digeste", "asthmae", "memrye", "dyslipe"]
    for k in ("nchronic", "adl", "married", "socwk"):
        P[k] = np.nan
    for w in range(1, 5):
        m = P.wave == w
        ids = P.loc[m, "ID"]
        P.loc[m, "nchronic"] = ids.map(H[[f"r{w}{c}" for c in conds]].sum(1, min_count=7)).values
        P.loc[m, "adl"] = ids.map((H[f"r{w}adlab_c"] > 0).astype(float).where(H[f"r{w}adlab_c"].notna())).values
        P.loc[m, "married"] = ids.map(H[f"r{w}mstat"].isin([1, 3]).astype(float).where(H[f"r{w}mstat"].notna())).values
        P.loc[m, "socwk"] = ids.map(H[f"r{w}socwk"]).values

    # cascade: diagnosed (ever, emotional/psychiatric) and current treatment
    P["dx"] = np.nan
    P["rx"] = np.nan
    for w in range(1, 5):
        m = P.wave == w
        P.loc[m, "dx"] = P.loc[m, "ID"].map(H[f"r{w}psyche"]).values
        P.loc[m, "rx"] = P.loc[m, "ID"].map(H[f"r{w}rxpsych"]).values
    prior = H[[f"r{w}psyche" for w in range(1, 5)]].max(1)
    d5 = rd("CHARLS2020/raw_dta/Health_Status_and_Functioning.dta", ["ID", "da003_11_", "da002_11_"]).set_index("ID")
    ever5 = pd.concat([prior, d5.da003_11_.eq(1).astype(float).where(d5.da003_11_.notna()),
                       d5.da002_11_.isin([1, 2, 3]).astype(float)], axis=1).max(1)
    m = P.wave == 5
    P.loc[m, "dx"] = P.loc[m, "ID"].map(ever5).values
    h6 = w6_concat("Health_Status_and_Functioning.dta", ["da011_11_", "da012_11_", "da034_11_", "da008"], si6).set_index("ID")
    ever6 = pd.concat([ever5.reindex(h6.index), h6.da011_11_.eq(1).astype(float).where(h6.da011_11_.notna()),
                       h6.da012_11_.isin([1, 2, 3]).astype(float)], axis=1).max(1)
    m = P.wave == 6
    P.loc[m, "dx"] = P.loc[m, "ID"].map(ever6).values
    P.loc[m, "rx"] = P.loc[m, "ID"].map(h6.da034_11_.eq(1).astype(float)).fillna(0).values
    P.loc[m & P.dx.isna(), "dx"] = 0
    P["help_attitude"] = np.nan
    P.loc[m, "help_attitude"] = P.loc[m, "ID"].map(h6.da008).values  # 1 sick need doctor, 2 cheer up, 997 DK

    # death before next wave
    P["died_next"] = np.nan
    for w in range(1, 4):
        st = H[f"r{w + 1}iwstat"]
        m = P.wave == w
        P.loc[m, "died_next"] = P.loc[m, "ID"].map(st.eq(5).astype(float).where(st.isin([1, 4, 5]))).values
    m = P.wave == 4
    P.loc[m, "died_next"] = P.loc[m, "ID"].map(pd.to_numeric(si5.set_index("ID").died, errors="coerce")).values
    m = P.wave == 5
    P.loc[m, "died_next"] = P.loc[m, "ID"].map(pd.to_numeric(si6.set_index("ID").died, errors="coerce")).values

    P["dep"] = (P.cesd >= 10).astype(float).where(P.cesd.notna())
    P = P.sort_values(["ID", "wave"]).reset_index(drop=True)

    # ---------- audit: recompute vs harmonized derived CES-D (waves 1–4)
    cmp = []
    for w in range(1, 5):
        m = (P.wave == w)
        h = P.loc[m, "ID"].map(H[f"r{w}cesd10"])
        ok = h.notna() & P.loc[m, "cesd"].notna() & (P.loc[m, "n_items"] == 10)
        diff = (P.loc[m, "cesd"][ok] - h[ok]).abs()
        cmp.append(dict(wave=w, n_compared=int(ok.sum()), exact_match=float((diff < 1e-9).mean()),
                        max_abs_diff=float(diff.max()),
                        dep_agree=float(((P.loc[m, "cesd"][ok] >= 10) == (h[ok] >= 10)).mean())))
    audit["cesd_vs_harmonized"] = cmp
    audit["dup_id_wave"] = int(P.duplicated(["ID", "wave"]).sum())
    audit["n_rows"] = len(P)
    audit["missing_age"] = int(P.age.isna().sum())
    audit["missing_sex"] = int(P.sex.isna().sum())
    P.to_pickle(cache)
    pd.Series(audit).to_json(WORK / "audit.json")
    return P, audit


if __name__ == "__main__":
    P, a = build_panel(force=True)
    print(P.groupby("wave").agg(n=("ID", "size"), cesd=("cesd", "mean"), dep=("dep", "mean"), age=("age", "median"),
                                w=("w", lambda s: s.notna().mean()), died=("died_next", "mean"), dx=("dx", "mean"), rx=("rx", "mean")))
    print(a)
