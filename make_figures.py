"""Build the README figures in images/ (a drafting-sheet drawing set with isometric 3D views).

    python make_figures.py

Reads outputs/events.csv (written by run_analysis.py) for the event-level views. The summary
tables (event-time profile, earnings day vs other days, regression results, risk profile) are
copied from the README sections that run_analysis.py prints them to; each figure's SRC line says
which. Needs matplotlib, numpy, pandas and Pillow.
"""
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "images")
TICKERS = ["V", "MA", "AXP", "PYPL", "FIS", "GPN"]

PAPER, FINE, MAJOR = "#0d3b2e", "#16493a", "#225d4a"
INK, INK2, INK3 = "#eefaf3", "#a8d6c1", "#7db49b"
AMBER, CORAL = "#ffc65c", "#ff8a73"
COL = {"V": "#ffffff", "MA": "#ffc65c", "AXP": "#9fd8ff", "PYPL": "#d7f58a", "FIS": "#ff9ec7", "GPN": "#c9b6ff"}
MONO, POSTER = "DejaVu Sans Mono", "Anton"
DPI = 150
NSHEETS = 4

plt.rcParams.update({"font.family": MONO, "text.color": INK, "font.size": 8.5, "text.parse_math": False})


# ------------------------------------------------------------------ blueprint furniture
def paper(bg, w, h, step=0.1):
    bg.add_patch(Rectangle((0, 0), w, h, fc=PAPER, ec="none"))
    for k, x in enumerate(np.arange(0, w + 1e-9, step)):
        bg.axvline(x, color=MAJOR if k % 10 == 0 else FINE, lw=0.55 if k % 10 == 0 else 0.3)
    for k, y in enumerate(np.arange(0, h + 1e-9, step)):
        bg.axhline(y, color=MAJOR if k % 10 == 0 else FINE, lw=0.55 if k % 10 == 0 else 0.3)


def sheet(w, h, no, title, sub, src):
    fig = plt.figure(figsize=(w, h), facecolor=PAPER)
    bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
    bg.set_xlim(0, w)
    bg.set_ylim(0, h)
    bg.set_axis_off()
    paper(bg, w, h)
    bg.add_patch(Rectangle((0.12, 0.12), w - 0.24, h - 0.24, fc="none", ec=INK, lw=1.4))
    bg.add_patch(Rectangle((0.17, 0.17), w - 0.34, h - 0.34, fc="none", ec=INK2, lw=0.5))
    bg.text(0.38, h - 0.36, title, fontsize=14, family=POSTER, color=INK, va="top")
    bg.text(0.38, h - 0.80, sub, fontsize=7.2, color=INK2, va="top", linespacing=1.5)
    bw, bh = 3.55, 0.62
    x0, y0 = w - 0.17 - bw, 0.17
    bg.add_patch(Rectangle((x0, y0), bw, bh, fc=PAPER, ec=INK, lw=0.9))
    bg.plot([x0, x0 + 2.55], [y0 + bh / 2, y0 + bh / 2], color=INK, lw=0.6)
    bg.plot([x0 + 2.55, x0 + 2.55], [y0, y0 + bh], color=INK, lw=0.6)
    bg.text(x0 + 0.08, y0 + bh * 0.75, "PAY-ES · EARNINGS EVENT STUDY", fontsize=6.4, va="center", color=INK)
    bg.text(x0 + 0.08, y0 + bh * 0.25, "Y. LATIF · PRINCETON · 2026", fontsize=6.0, va="center", color=INK2)
    bg.text(x0 + 3.05, y0 + bh * 0.72, "SHEET", fontsize=5.6, va="center", ha="center", color=INK2)
    bg.text(x0 + 3.05, y0 + bh * 0.30, f"{no:02d} / {NSHEETS:02d}", fontsize=8, va="center", ha="center", color=AMBER)
    bg.text(0.38, 0.30, "SRC: " + src, fontsize=5.9, color=INK3, va="bottom")
    return fig, bg


def iso3d(fig, rect, elev=24, azim=-58):
    ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_facecolor((0, 0, 0, 0))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0.0))
        a.line.set_color(INK2)
        a.line.set_linewidth(0.7)
        a._axinfo["grid"].update(color=(0.66, 0.84, 0.76, 0.25), linewidth=0.4, linestyle="-")
        a._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.3)
    ax.tick_params(colors=INK2, labelsize=6.6, pad=1)
    return ax


def box(ax, x, y, z0, dx, dy, dz, color, alpha=0.55, lw=0.8):
    v = [(x + i * dx, y + j * dy, z) for z in (z0, z0 + dz) for j in (0, 1) for i in (0, 1)]
    f = [[v[0], v[1], v[3], v[2]], [v[4], v[5], v[7], v[6]], [v[0], v[1], v[5], v[4]],
         [v[2], v[3], v[7], v[6]], [v[0], v[2], v[6], v[4]], [v[1], v[3], v[7], v[5]]]
    pc = Poly3DCollection(f, linewidths=lw)
    pc.set_facecolor([to_rgba(color, alpha * a) for a in (0.3, 1.0, 0.6, 0.45, 0.45, 0.8)])
    pc.set_edgecolor(to_rgba(color, 0.95))
    ax.add_collection3d(pc)


def plane(ax, xs, ys, z, color, alpha=0.18):
    X, Y = np.meshgrid(xs, ys)
    ax.plot_surface(X, Y, np.full_like(X, z, dtype=float), color=color, alpha=alpha, shade=False)
    ax.plot([xs[0], xs[1], xs[1], xs[0], xs[0]], [ys[0], ys[0], ys[1], ys[1], ys[0]], [z] * 5, color=color, lw=0.8)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, facecolor=PAPER)
    plt.close(fig)
    print("wrote images/" + name)


def load_events():
    return pd.read_csv(os.path.join(ROOT, "outputs", "events.csv"))


def scatter_events(ax, e):
    for t in TICKERS:
        d = e[e.ticker == t]
        ax.scatter(d.surprise_w, d.pre60 * 100, d.car_0_1 * 100, s=16, color=COL[t], edgecolors=PAPER,
                   linewidths=0.4, depthshade=False, label=t)
        for _, r in d.iterrows():          # drop line to the zero plane: reads as a 3D stem plot
            ax.plot([r.surprise_w] * 2, [r.pre60 * 100] * 2, [0, r.car_0_1 * 100], color=COL[t], lw=0.35,
                    alpha=0.55)
    plane(ax, [-15, 50], [-45, 35], 0, INK2, alpha=0.10)
    ax.set_xlim(-15, 50)
    ax.set_ylim(-45, 35)
    ax.set_zlim(-25, 16)
    ax.set_xlabel("EPS SURPRISE (PP)", fontsize=6.2, color=INK2, labelpad=0)
    ax.set_ylabel("PRIOR 60D RUN-UP (%)", fontsize=6.2, color=INK2, labelpad=0)
    ax.set_zlabel("CAR [0,+1] (%)", fontsize=6.2, color=INK2, labelpad=-2)


# ------------------------------------------------------------------ hero (animated)
def hero():
    e = load_events()
    frames = []
    n = int(os.environ.get("HERO_FRAMES", 48))
    for k in range(n):
        az = -60 + 360 * k / n
        fig = plt.figure(figsize=(10, 4.2), facecolor=PAPER)
        bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
        bg.set_xlim(0, 10)
        bg.set_ylim(0, 4.2)
        bg.set_axis_off()
        paper(bg, 10, 4.2, step=0.125)
        bg.add_patch(Rectangle((0.1, 0.1), 9.8, 4.0, fc="none", ec=INK, lw=1.3))
        bg.add_patch(Rectangle((0.15, 0.15), 9.7, 3.9, fc="none", ec=INK2, lw=0.4))
        bg.text(0.42, 3.80, "PAYMENTS EARNINGS EVENT STUDY · 2019-2026", fontsize=7.6, color=INK2, va="top")
        bg.text(0.40, 3.45, "150", fontsize=56, family=POSTER, color=INK, va="top")
        bg.text(1.90, 3.14, "EARNINGS", fontsize=15, family=POSTER, color=INK2, va="top")
        bg.text(1.90, 2.80, "RELEASES", fontsize=15, family=POSTER, color=INK2, va="top")
        bg.text(0.44, 2.05, "2-6×", fontsize=30, family=POSTER, color=AMBER, va="top")
        bg.text(0.44, 1.28, "BIGGER MOVES ON EARNINGS DAYS", fontsize=7.6, color=INK2, va="top")
        bg.text(0.44, 1.02, "THE BEAT DID NOT PREDICT THE DIRECTION", fontsize=7.6, color=INK2, va="top")
        for i, t in enumerate(TICKERS):
            bg.text(0.44 + i * 0.52, 0.55, t, fontsize=7.4, color=COL[t], va="center")
        ax = iso3d(fig, [0.34, 0.03, 0.66, 0.97], elev=22, azim=az)
        scatter_events(ax, e)
        ax.set_box_aspect((1.6, 1.3, 1.0), zoom=0.92)
        bg.text(9.75, 0.26, "FIG. A  EACH POINT = ONE RELEASE: SURPRISE × RUN-UP × 2-DAY ABNORMAL RETURN",
                fontsize=6.4, color=INK3, ha="right")
        buf = io.BytesIO()
        fig.savefig(buf, dpi=100, facecolor=PAPER)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    pal = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(os.path.join(OUT, "hero.gif"), save_all=True, append_images=q[1:], duration=90, loop=0, optimize=True)
    print("wrote images/hero.gif", f"{os.path.getsize(os.path.join(OUT, 'hero.gif')) / 1e6:.1f} MB")


# ------------------------------------------------------------------ 01 event-time terrain
# README "Event-time profile": mean |abnormal return| in %, by trading day relative to day 0
PROFILE = {
    "V": [0.76, 0.58, 0.59, 0.76, 2.54, 1.31, 0.83, 0.65, 1.04],
    "MA": [0.74, 0.71, 1.56, 2.03, 1.07, 0.99, 1.07, 0.80, 0.92],
    "AXP": [1.09, 0.68, 0.99, 3.80, 1.36, 1.04, 0.85, 0.89, 1.04],
    "PYPL": [1.15, 0.87, 1.37, 3.89, 5.61, 1.83, 2.02, 1.30, 1.55],
    "FIS": [1.29, 1.01, 1.27, 5.10, 2.06, 1.44, 1.32, 1.03, 1.13],
    "GPN": [1.37, 1.13, 1.10, 5.53, 1.83, 1.34, 1.59, 1.25, 1.61],
}
DAYS = list(range(-3, 6))


def terrain():
    fig, bg = sheet(10, 5.0, 1, "EVENT-TIME TERRAIN: WHEN THE MOVE HAPPENS",
                    "Mean absolute abnormal return (%) by trading day around each earnings announcement, 25 "
                    "releases per stock.\nVisa reports after the close and peaks on day +1; MA, AXP, FIS and GPN "
                    "peak on day 0. PYPL peaks on +1 with a large day 0 (mixed timestamps).",
                    "README, event-time profile (run_analysis.py); market model vs SPY")
    ax = iso3d(fig, [-0.02, 0.02, 0.72, 0.84], elev=30, azim=-62)
    for jj in range(len(TICKERS) - 1, -1, -1):
        t = TICKERS[jj]
        peak = int(np.argmax(PROFILE[t]))
        for i, v in enumerate(PROFILE[t]):
            box(ax, i, jj * 1.15, 0, 0.66, 0.7, v, COL[t], alpha=0.62 if i == peak else 0.30,
                lw=1.0 if i == peak else 0.5)
        ax.text(9.4, jj * 1.15 + 0.35, 0, t, color=COL[t], fontsize=7.2)
    ax.set_xticks(np.arange(9) + 0.33, [f"{d:+d}" if d else "0" for d in DAYS], fontsize=6.4)
    ax.set_xlabel("TRADING DAY vs ANNOUNCEMENT", fontsize=6, color=INK2, labelpad=1)
    ax.set_yticks([])
    ax.set_zticks([2, 4, 6], ["2%", "4%", "6%"])
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 6.9)
    ax.set_zlim(0, 6.2)
    ax.set_box_aspect((1.9, 1.45, 0.8))

    bg.text(7.3, 3.70, "PEAK DAY", fontsize=7.5, color=AMBER)
    for k, t in enumerate(TICKERS):
        p = int(np.argmax(PROFILE[t]))
        bg.text(7.3, 3.40 - k * 0.27, t, fontsize=7.0, color=COL[t])
        bg.text(7.95, 3.40 - k * 0.27, f"day {DAYS[p]:+d}" if DAYS[p] else "day 0", fontsize=7.0, color=INK)
        bg.text(8.75, 3.40 - k * 0.27, f"{PROFILE[t][p]:.2f}%", fontsize=7.0, color=INK2)
    bg.text(7.3, 1.55, "Highlighted block = each stock's peak.", fontsize=6.2, color=INK2)
    bg.text(7.3, 1.32, "Supports the timing used in the study.", fontsize=6.2, color=INK2)
    save(fig, "event_terrain.png")


# ------------------------------------------------------------------ 02 earnings day vs other days
# README table: mean |abnormal return| in %, earnings reaction day vs all other days
VS = {"V": (2.56, 0.78), "MA": (2.00, 0.87), "AXP": (3.81, 0.98), "PYPL": (7.90, 1.35), "FIS": (5.25, 1.11),
      "GPN": (5.56, 1.18)}


def earnings_vs_other():
    fig, bg = sheet(10, 4.8, 2, "EARNINGS DAYS MOVE 2-6× MORE THAN NORMAL DAYS",
                    "Mean absolute abnormal return: grey block = all other days, coloured block = earnings reaction "
                    "day.\nH1 supported for every stock (Welch t-test per stock, p ≤ 0.002, n = 25).",
                    "README, section 2 (event_study.py and run_analysis.py)")
    ax = iso3d(fig, [0.0, 0.03, 0.68, 0.8], elev=22, azim=-60)
    for i, t in enumerate(TICKERS):
        ed, od = VS[t]
        x = i * 1.5
        box(ax, x, 0.9, 0, 0.6, 0.6, od, INK3, alpha=0.35, lw=0.6)
        box(ax, x, 0, 0, 0.6, 0.6, ed, COL[t], alpha=0.55, lw=1.0)
        ax.text(x + 0.3, 0.3, ed + 0.55, f"{ed / od:.1f}×", ha="center", fontsize=10, color=COL[t], family=POSTER)
        ax.text(x + 0.3, -0.9, 0, t, ha="center", fontsize=7.2, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([0, 2, 4, 6, 8], ["0%", "2%", "4%", "6%", "8%"])
    ax.set_xlim(-0.3, 8.4)
    ax.set_ylim(-0.4, 1.8)
    ax.set_zlim(0, 9)
    ax.set_box_aspect((2.3, 0.6, 1.0))

    x0, y0 = 6.95, 3.45
    for dx, h in ((0, "STOCK"), (0.75, "EARN"), (1.55, "OTHER"), (2.35, "RATIO")):
        bg.text(x0 + dx, y0, h, fontsize=6.2, color=AMBER)
    bg.plot([x0 - 0.05, x0 + 2.85], [y0 - 0.12, y0 - 0.12], color=INK2, lw=0.6)
    for k, t in enumerate(TICKERS):
        ed, od = VS[t]
        y = y0 - 0.32 - k * 0.24
        bg.text(x0, y, t, fontsize=6.6, color=COL[t])
        bg.text(x0 + 0.75, y, f"{ed:.2f}%", fontsize=6.6, color=INK)
        bg.text(x0 + 1.55, y, f"{od:.2f}%", fontsize=6.6, color=INK2)
        bg.text(x0 + 2.35, y, f"{ed / od:.1f}×", fontsize=6.6, color=INK)
    save(fig, "earnings_vs_other.png")


# ------------------------------------------------------------------ 03 does the surprise predict the move?
def surprise_cloud():
    e = load_events()
    fig, bg = sheet(10, 5.0, 3, "DOES THE BEAT PREDICT THE MOVE? NOT IN THIS SAMPLE.",
                    "Each point is one release: EPS surprise × prior 60-day market-adjusted run-up × CAR[0,+1]. If "
                    "H2 or H3 held, the cloud would tilt;\nit doesn't. Hypotheses and windows were written down "
                    "before the tests were run.",
                    "outputs/events.csv (150 events); regression results from README section 2")
    ax = iso3d(fig, [-0.03, 0.03, 0.64, 0.82], elev=18, azim=-50)
    scatter_events(ax, e)
    ax.set_box_aspect((1.6, 1.3, 1.0))
    rows = [("H2  surprise → CAR, peers", "+0.0007", "0.17"), ("H2  surprise → CAR, V+MA", "+0.0012", "0.10"),
            ("H3  run-up → CAR, peers", "+0.023", "0.73"), ("H3  run-up → CAR, V+MA", "+0.067", "0.42")]
    x0, y0 = 6.25, 3.72
    bg.text(x0, y0, "TEST", fontsize=6.2, color=AMBER)
    bg.text(x0 + 2.25, y0, "SLOPE", fontsize=6.2, color=AMBER)
    bg.text(x0 + 3.05, y0, "p", fontsize=6.2, color=AMBER)
    bg.plot([x0 - 0.05, x0 + 3.45], [y0 - 0.12, y0 - 0.12], color=INK2, lw=0.6)
    for k, (a, b, c) in enumerate(rows):
        y = y0 - 0.34 - k * 0.25
        bg.text(x0, y, a, fontsize=6.4, color=INK)
        bg.text(x0 + 2.25, y, b, fontsize=6.4, color=INK2)
        bg.text(x0 + 3.05, y, c, fontsize=6.4, color=INK)
    bg.text(x0, 2.30, "NOT SUPPORTED", fontsize=11, family=POSTER, color=CORAL)
    bg.text(x0, 2.02, "2 of 36 p-values fall below 0.05, about", fontsize=6.3, color=INK2)
    bg.text(x0, 1.82, "the rate chance alone produces; both", fontsize=6.3, color=INK2)
    bg.text(x0, 1.62, "have the wrong sign.", fontsize=6.3, color=INK2)
    for i, t in enumerate(TICKERS):
        bg.text(x0 + i * 0.55, 1.20, t, fontsize=7, color=COL[t])
    save(fig, "surprise_cloud.png")


# ------------------------------------------------------------------ 04 V vs MA
def v_vs_ma():
    risk = pd.read_csv(os.path.join(ROOT, "outputs", "risk_summary.csv"), index_col=0)
    fig, bg = sheet(10, 4.8, 4, "VISA VS MASTERCARD: WHERE THE GAP CAME FROM",
                    "Sum of daily V-minus-MA return gaps over the last 252 trading days, split into the two "
                    "companies' earnings windows and every other day.\nEarnings explain about a quarter of the "
                    "gap; the rest built up on ordinary days.",
                    "README section 3 (gap_decomposition in event_study.py); outputs/risk_summary.csv")
    ax = iso3d(fig, [0.0, 0.03, 0.5, 0.8], elev=20, azim=-58)
    parts = [("EARNINGS WINDOWS", 1.93, AMBER), ("OTHER DAYS", 5.59, INK2)]
    z = 0
    for lab, v, c in parts:
        box(ax, 0, 0, z, 1, 1, v, c, alpha=0.5, lw=1.0)
        ax.text(1.6, 0.5, z + v / 2, f"+{v:.2f} pts  {lab}", fontsize=7.2, color=c, va="center")
        z += v
    ax.text(0.5, 0.5, z + 1.1, "+7.51 pts TOTAL", ha="center", fontsize=12, color=INK, family=POSTER)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([0, 2, 4, 6, 8], ["0", "2", "4", "6", "8"])
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylim(-0.2, 1.4)
    ax.set_zlim(0, 9)
    ax.set_box_aspect((1.4, 0.7, 1.2))

    cols = [("", 0), ("TOTAL RET", 0.55), ("ANN VOL", 1.55), ("MAX DD", 2.45), ("BETA", 3.30), ("SHARPE", 3.95)]
    x0, y0 = 4.95, 3.45
    for h, dx in cols:
        bg.text(x0 + dx, y0, h, fontsize=6.0, color=AMBER)
    bg.plot([x0 - 0.05, x0 + 4.6], [y0 - 0.12, y0 - 0.12], color=INK2, lw=0.6)
    for k, name in enumerate(["V", "MA", "SPY"]):
        r = risk.loc[name]
        y = y0 - 0.36 - k * 0.27
        c = COL.get(name, INK2)
        bg.text(x0, y, name, fontsize=6.8, color=c)
        bg.text(x0 + 0.55, y, f"{r['Total return']:+.2%}", fontsize=6.6, color=INK)
        bg.text(x0 + 1.55, y, f"{r['Ann. vol']:.2%}", fontsize=6.6, color=INK)
        bg.text(x0 + 2.45, y, f"{r['Max drawdown']:.2%}", fontsize=6.6, color=CORAL)
        bg.text(x0 + 3.30, y, f"{r['Beta vs SPY']:.2f}", fontsize=6.6, color=INK)
        bg.text(x0 + 3.95, y, f"{r['Sharpe']:+.2f}", fontsize=6.6, color=INK)
    bg.text(x0, 2.25, "RISK PROFILE, 2025-10-03 TO 2026-10-02", fontsize=6.4, color=INK2)
    bg.text(x0, 1.85, "V's 8.8-point lead over MA is about 0.6-0.7 standard", fontsize=6.3, color=INK2)
    bg.text(x0, 1.65, "deviations of the pair's tracking error: ordinary.", fontsize=6.3, color=INK2)
    bg.text(x0, 1.35, "Daily return correlation V/MA: 0.86.", fontsize=6.3, color=INK2)
    save(fig, "v_vs_ma.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    only = os.environ.get("ONLY", "")
    jobs = {"hero": hero, "terrain": terrain, "vs": earnings_vs_other, "cloud": surprise_cloud, "vma": v_vs_ma}
    for k, f in jobs.items():
        if not only or k in only.split(","):
            f()
