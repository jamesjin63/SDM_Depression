"""Fig. 1 — stock-and-flow diagram in standard system dynamics notation (Sterman 2000 / Vensim conventions).

Stocks = rectangles; flows = double-line pipes with bow-tie valves; clouds = sources/sinks outside the boundary;
thin curved arrows = information links with polarity (+/−); circular arrows = feedback loops (R/B);
coloured tags = policy levers acting on a rate or stock. Orthogonal routing, no pipe–pipe crossings; the one
unavoidable link–pipe crossing (M → free capacity over the T → R pipe) is drawn with a white casing.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

NPG = dict(red="#E64B35", cyan="#4DBBD5", teal="#00A087", navy="#3C5488", brown="#7E6148", lav="#8491B4",
           cyan_ink="#167B96", teal_ink="#007A66", red_ink="#C8321E")
INK, SUB, PIPE, LINK = "#1A1A1A", "#5C6470", "#3B4450", "#3C5488"
FS, FS_S = 6.4, 5.8          # main / small font (pt)


def draw(fig_dir, name="Fig1_model_structure_policy_levers", width_in=7.07):
    X0, X1, Y0, Y1 = 0.0, 112.0, -11.9, 80.0
    fig = plt.figure(figsize=(width_in, width_in * (Y1 - Y0) / (X1 - X0)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect("equal")
    ax.axis("off")

    # ------------------------------------------------------------------ primitives
    def stock(x0, y0, x1, y1, name, code, lines2=None):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec=INK, lw=1.15, zorder=4))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(cx, cy + 1.3, name, ha="center", va="center", fontsize=FS + 0.3, fontweight="bold", color=INK,
                zorder=5, linespacing=1.15)
        ax.text(cx, y0 + 1.7, code, ha="center", va="center", fontsize=FS_S, color=SUB, zorder=5)

    def valve(v, d, c=PIPE):
        v, d = np.asarray(v, float), np.asarray(d, float)
        n = np.array([-d[1], d[0]])
        L, H = 1.05, 1.15
        for s in (-1, 1):
            ax.add_patch(Polygon([v + s * d * L + n * H, v + s * d * L - n * H, v], closed=True, fc="white", ec=c,
                                 lw=0.9, zorder=5, joinstyle="miter"))

    def pipe(pts, valve_seg=0, valve_frac=0.5, c=PIPE, label=None, lpos=None, ha="center", va="center", lc=None):
        P = [np.asarray(p, float) for p in pts]
        d_last = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
        AL, AW = 1.7, 1.05
        tip = P[-1].copy()
        P[-1] = tip - d_last * AL * 0.9
        xs, ys = [p[0] for p in P], [p[1] for p in P]
        ax.plot(xs, ys, color=c, lw=3.3, solid_joinstyle="miter", solid_capstyle="butt", zorder=2)
        ax.plot(xs, ys, color="white", lw=1.35, solid_joinstyle="miter", solid_capstyle="butt", zorder=2.1)
        nl = np.array([-d_last[1], d_last[0]])
        base = tip - d_last * AL
        ax.add_patch(Polygon([tip, base + nl * AW, base - nl * AW], closed=True, fc=c, ec=c, lw=0.5, zorder=3))
        a, b = np.asarray(pts[valve_seg], float), np.asarray(pts[valve_seg + 1], float)
        d = (b - a) / np.linalg.norm(b - a)
        v = a + (b - a) * valve_frac
        valve(v, d, c)
        if label:
            ax.text(*lpos, label, ha=ha, va=va, fontsize=FS_S, color=lc or "#2B3137", zorder=6, linespacing=1.15)
        return v

    def cloud(x, y, s=1.0):
        bumps = [(-1.15, -0.1, 0.95), (-0.35, 0.55, 1.05), (0.65, 0.45, 1.0), (1.2, -0.15, 0.85), (0.1, -0.45, 0.95)]
        for dx, dy, r in bumps:
            ax.add_patch(Circle((x + dx * s, y + dy * s), r * s, fc="white", ec=PIPE, lw=0.8, zorder=3))
        for dx, dy, r in bumps:
            ax.add_patch(Circle((x + dx * s, y + dy * s), r * s - 0.16, fc="white", ec="none", zorder=3.1))

    def link(p, q, sign, rad=0.0, c=LINK, spos=0.86, soff=(0.9, 0.0), lw=0.8, halo=False):
        ap = ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, color=c, lw=lw,
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4.5))
        if halo:   # white casing so a link crossing a pipe reads as passing over it
            ap.set_path_effects([pe.Stroke(linewidth=lw + 2.6, foreground="white"), pe.Normal()])
        if sign:
            p_, q_ = np.asarray(p, float), np.asarray(q, float)
            s = p_ + (q_ - p_) * spos + np.asarray(soff)
            ax.text(*s, sign, ha="center", va="center", fontsize=FS + 0.6, fontweight="bold", color=c, zorder=6)

    def loop(x, y, name, c, r=2.15, ccw=True):
        t1, t2 = (65, 385) if ccw else (155, 475)
        ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=t1, theta2=t2 - 40, color=c, lw=0.9, zorder=6))
        th = np.deg2rad(t2 - 40)
        e = np.array([x + r * np.cos(th), y + r * np.sin(th)])
        tang = np.array([-np.sin(th), np.cos(th)])
        nrm = np.array([np.cos(th), np.sin(th)])
        ax.add_patch(Polygon([e + tang * 0.95, e - nrm * 0.55, e + nrm * 0.55], closed=True, fc=c, ec=c, lw=0.3, zorder=6))
        ax.text(x, y, name, ha="center", va="center", fontsize=FS, fontweight="bold", color=c, zorder=7)

    def lever(x, y, code, label, c, tc, w=11.6, h=4.4):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=to_rgba(c, 0.13), ec=c, lw=0.9, zorder=5))
        ax.text(x, y + 0.85, code, ha="center", va="center", fontsize=FS_S, fontweight="bold", color=tc, zorder=6)
        ax.text(x, y - 0.95, label, ha="center", va="center", fontsize=FS_S - 0.3, color=tc, zorder=6)

    # ------------------------------------------------------------------ stocks
    top0, top1, bot0, bot1 = 54.0, 64.0, 16.0, 26.0
    stock(2, top0, 15, top1, "Never\npositive", "N")
    stock(27, top0, 43, top1, "Symptomatic,\nunrecognised", "U")
    stock(54, top0, 69, top1, "Recognised,\nwaiting", "W")
    stock(85, top0, 101, top1, "Acute\ntreatment", "T")
    stock(27, bot0, 43, bot1, "Remitted,\nno care", "R")
    stock(91, bot0, 107, bot1, "Post-remission\ncare", "M")
    stock(70, 34, 86, 42, "Treatment\ncapacity H(t)", "staff time")

    # ------------------------------------------------------------------ flows (pipes)
    cloud(8.5, 76.5)
    pipe([(8.5, 74.9), (8.5, top1)], valve_frac=0.48, label="Entry at\nage 45", lpos=(6.6, 69.6), ha="right")
    v_on = pipe([(15, 59), (27, 59)], label="First onset\na", lpos=(22.2, 54.0), va="top")
    v_rec = pipe([(43, 59), (54, 59)], label="Recognition\nδ(t)", lpos=(48.5, 54.0), va="top")
    v_start = pipe([(69, 59), (85, 59)], valve_frac=0.5, label="Treatment\nstart", lpos=(77, 61.0), va="bottom")
    v_drop = pipe([(97, top1), (97, 74), (35, 74), (35, top1)], valve_seg=1, valve_frac=0.5,
                  label="Stops treatment without remission", lpos=(66, 76.0), va="bottom")
    pipe([(97, top0), (97, bot1)], label="Remission,\nto care\np_rem × p_maint", lpos=(99.2, 41.5), ha="left")
    pipe([(88.3, top0), (88.3, 21.8), (43, 21.8)], valve_seg=1, valve_frac=0.36,
         label="Remission, no care\np_rem × (1 − p_maint)", lpos=(71.0, 23.4), va="bottom")
    pipe([(40, top0), (40, bot1)], valve_frac=0.5, label="Natural\nremission b", lpos=(41.8, 40), ha="left")
    pipe([(30, bot1), (30, top0)], valve_frac=0.5, c=NPG["red"], label="Relapse\nc (≫ a)", lpos=(28.0, 40),
         ha="right", lc=NPG["red_ink"])
    pipe([(57, top0), (57, 24.6), (43, 24.6)], valve_seg=1, valve_frac=0.5, label="Natural\nremission b",
         lpos=(50, 26.4), va="bottom")
    v_end = pipe([(91, 18.6), (43, 18.6)], valve_frac=0.3, label="End of care  1/dur_M", lpos=(61, 17.1), va="top")
    pipe([(97, bot0), (97, 9), (17.5, 9), (17.5, 56.0), (27, 56.0)], valve_seg=1, valve_frac=0.5, c=NPG["teal"],
         label="Relapse during care  c × RR_maint", lpos=(57, 6.6), va="top", lc=NPG["teal_ink"])
    cloud(61.2, 38.0)
    v_hire = pipe([(63.6, 38.0), (70, 38.0)], valve_frac=0.5, label="Training delay\n(3rd order)",
                  lpos=(63.4, 34.2), va="top", ha="center")

    # ------------------------------------------------------------------ auxiliaries & information links
    ax.text(78, 48.3, "Free capacity", ha="center", va="center", fontsize=FS_S + 0.2, fontweight="bold", color=LINK, zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    link((78, 42.2), (78, 47.0), "+", spos=0.5, soff=(1.0, 0))
    link((77.2, 49.6), (v_start[0], v_start[1] - 1.3), "+", spos=0.55, soff=(-1.1, 0))
    link((86.4, 54.0), (82.5, 48.9), "−", rad=0.22, spos=0.75, soff=(1.3, 0.3))
    link((92.5, bot1 + 0.7), (82.8, 47.6), "−", rad=0.22, spos=0.9, soff=(1.0, -1.2), halo=True)

    # ------------------------------------------------------------------ policy levers
    lever(21.0, 68.5, "S5", "Prevention", NPG["brown"], NPG["brown"])
    link((v_on[0], 66.3), (v_on[0], v_on[1] + 1.3), "−", c=NPG["brown"], spos=0.5, soff=(1.1, 0))
    lever(48.5, 68.5, "S1", "Screening", NPG["cyan"], NPG["cyan_ink"])
    link((48.5, 66.3), (v_rec[0], v_rec[1] + 1.3), "+", c=NPG["cyan_ink"], spos=0.5, soff=(1.1, 0))
    lever(66.5, 47.5, "S2", "Capacity", NPG["navy"], NPG["navy"], w=10.4)
    link((66.5, 45.3), (v_hire[0], v_hire[1] + 1.3), "+", c=NPG["navy"], spos=0.5, soff=(-1.1, 0))
    lever(v_end[0], 12.6, "S4", "Relapse prev.", NPG["teal"], NPG["teal_ink"], w=12.2)
    link((v_end[0], 14.8), (v_end[0], v_end[1] - 1.3), "−", c=NPG["teal_ink"], spos=0.5, soff=(1.1, 0))

    # ------------------------------------------------------------------ feedback loops
    loop(35, 33.5, "R1", NPG["red_ink"])
    loop(105.0, 32.5, "B1", INK, ccw=False)
    loop(81.9, 53.4, "B2", LINK, r=1.85)
    loop(50, 13.6, "B3", NPG["teal_ink"])

    # ------------------------------------------------------------------ legend strip
    ax.add_patch(FancyBboxPatch((1.0, -11.4), 110.0, 10.0, boxstyle="round,pad=0,rounding_size=0.8", fc="#F7F8FA",
                                ec="#DCE1E7", lw=0.7, zorder=1))
    ly = -4.4
    ax.add_patch(Rectangle((3.0, ly - 1.2), 4.4, 2.4, fc="white", ec=INK, lw=1.0, zorder=4))
    ax.text(8.3, ly, "Stock", fontsize=FS_S, va="center")
    pipe([(15.0, ly), (23.0, ly)])
    ax.text(23.9, ly, "Flow + valve", fontsize=FS_S, va="center")
    cloud(36.2, ly, s=0.75)
    ax.text(38.2, ly, "Source / sink", fontsize=FS_S, va="center")
    link((50.5, ly), (55.5, ly), "+", spos=0.5, soff=(0, 1.1))
    ax.text(56.3, ly, "Information link (polarity)", fontsize=FS_S, va="center")
    loop(77.6, ly, "R", INK, r=1.55)
    ax.text(80.6, ly, "Feedback loop (R reinforcing, B balancing)", fontsize=FS_S, va="center")
    ax.text(3.0, -8.0, "Stocks stratified by sex × 9 age groups (45–49 … ≥85), with ageing and deaths to a sink (excess mortality in U, W, T). "
            "Non-remitters repeat a course (p_cont) or drop out.",
            fontsize=FS_S - 0.5, va="center", color=SUB)
    ax.text(3.0, -9.9, "T and M use staff time.  S3 = S1 + S2;  S7 = national targets (capacity +26.8% and recognition ×1.8);  "
            "S4 also raises entry to post-remission care (p_maint).",
            fontsize=FS_S - 0.5, va="center", color=SUB)

    fig_dir = Path(fig_dir)
    fig.savefig(fig_dir / f"{name}.png", facecolor="white", dpi=450, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(fig_dir / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
