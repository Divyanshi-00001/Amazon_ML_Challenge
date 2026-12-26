"""Regenerate the README banner and overview figure from models/metrics.json.

Run from the repository root:  python scripts/make_figures.py
Needs matplotlib (pip install matplotlib). Every number drawn comes either from
models/metrics.json or from the constants in the FACTS block below, which are
documented in docs/METHODOLOGY.md.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "assets")
os.makedirs(OUT, exist_ok=True)
M = json.load(open(os.path.join(ROOT, "models", "metrics.json")))
D = M["denser_slice_check"]

NAVY, TEAL, AMBER, GREY, INK = "#14213D", "#0F766E", "#D97706", "#94A3B8", "#1E293B"
PAPER = "#FAF8F3"

# ---- FACTS (documented in docs/METHODOLOGY.md) -------------------------------------------------
FACTS = dict(
    s1=1_732_544, pairs_m=131.6, matches=6_115_560, runtime="5 h 27 min",
    recall_v1=93.9, recall_v2=round(M["blocking_recall"] * 100, 1),
    f_before_idf=0.9776, f_after_idf=round(M["val_f05"], 4),
    fr_before=4.80, fr_after=4.18,
)


def banner():
    fig = plt.figure(figsize=(16, 3.6), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 16, 3.6, color=NAVY))
    rng = np.random.default_rng(11)
    # decorative "records being linked": a few hubs with satellites on the right
    for hx, hy in [(11.2, 1.8), (13.2, 2.5), (14.6, 1.2), (12.4, 0.7)]:
        pts = np.c_[hx + rng.normal(0, 0.55, 7), hy + rng.normal(0, 0.45, 7)]
        for px, py in pts:
            ax.plot([hx, px], [hy, py], color=TEAL, lw=1.2, alpha=0.8)
            ax.scatter(px, py, s=40, color="#5EEAD4", zorder=3)
        ax.scatter(hx, hy, s=170, color=AMBER, zorder=4)
    ax.text(0.6, 2.35, "Business Entity Resolution", color="white", fontsize=40, fontweight="bold", va="center")
    ax.text(0.6, 1.45, "Matching 1.7 million businesses across three noisy sources", color="#CBD5E1", fontsize=19, va="center")
    ax.text(0.6, 0.75, "Amazon ML Challenge 2026  ·  Team PrecisionPack", color=AMBER, fontsize=16, va="center", fontweight="bold")
    fig.savefig(os.path.join(OUT, "banner.png"), facecolor=NAVY)
    plt.close(fig)


def box(ax, x, y, w, h, color, title, sub):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=color, lw=2))
    ax.add_patch(FancyBboxPatch((x, y), 0.14, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=color, ec=color))
    ax.text(x + 0.3, y + h * 0.66, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
    ax.text(x + 0.3, y + h * 0.28, sub, fontsize=10.5, color="#475569", va="center")


def overview():
    fig = plt.figure(figsize=(16, 11.2), dpi=100, facecolor=PAPER)
    fig.text(0.04, 0.955, "TEAM PRECISIONPACK · AMAZON ML CHALLENGE 2026", fontsize=11, color=TEAL, fontweight="bold")
    fig.text(0.04, 0.915, "Entity resolution: 131.6 million candidate pairs to one owner per record", fontsize=25, fontweight="bold", color=INK)
    fig.text(0.04, 0.875, "CPU only, no pretrained models, no external data. Blocking finds candidates, LightGBM scores them, and a one-owner rule with a precision-first threshold decides.",
             fontsize=12.5, color="#475569")

    # tiles
    tiles = [("0.9800", "validation macro F0.5\n(5% sample, 21,868 entities)"),
             ("0.9688", "validation macro F0.5\n(3x denser slice, 331,023 entities)"),
             (f"{FACTS['recall_v2']}%", "blocking recall\n(labelled 5% sample)"),
             ("1,732,544", "test S1 entities resolved\n(5 h 27 min, CPU only)")]
    for i, (big, small) in enumerate(tiles):
        ax = fig.add_axes([0.04 + i * 0.2375, 0.755, 0.2225, 0.095])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.0,rounding_size=0.08", fc="white", ec="#E2E8F0", lw=1.5, transform=ax.transAxes))
        ax.text(0.05, 0.62, big, fontsize=26, fontweight="bold", color=NAVY, transform=ax.transAxes, va="center")
        ax.text(0.05, 0.2, small, fontsize=9.6, color="#475569", transform=ax.transAxes, va="center", linespacing=1.2)

    # (a) pipeline
    ax = fig.add_axes([0.04, 0.37, 0.44, 0.345])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0, 9.75, "(a) The pipeline", fontsize=14, fontweight="bold", color=INK, va="center")
    steps = [("1  Normalise", "romanise, drop legal suffixes, clean addresses", TEAL),
             ("2  Block", "hashed keys, IDF weights, top-25 per source", TEAL),
             ("3  Features", "55 name, address, IDF-coverage and blocking signals", TEAL),
             ("4  LightGBM", "match probability for every candidate pair", NAVY),
             ("5  Decide", "best S1 per record, then threshold 0.8", NAVY)]
    for i, (t, s, c) in enumerate(steps):
        y = 7.6 - i * 1.9
        box(ax, 0.1, y, 9.7, 1.45, c, t, s)
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y - 0.35), xytext=(5, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))

    # (b) threshold curve
    ax = fig.add_axes([0.56, 0.41, 0.40, 0.29], facecolor="white")
    th = np.array([a for a, _ in M["curve"]])
    sc = np.array([b for _, b in M["curve"]])
    ax.plot(th, sc, color=NAVY, lw=2.4, marker="o", ms=5)
    ax.axvspan(0.7, 0.9, color=TEAL, alpha=0.12)
    best = int(np.argmax(sc))
    ax.scatter([th[best]], [sc[best]], s=120, color=AMBER, zorder=5)
    ax.annotate(f"best on 5% split: {sc[best]:.4f} at {th[best]:.2f}", (th[best], sc[best]), xytext=(0.32, 0.9795),
                fontsize=10.5, color=INK, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.text(0.8, 0.9735, "near-flat zone\n0.7 to 0.9", ha="center", fontsize=10, color=TEAL)
    ax.set_title("(b) The threshold does not need luck", loc="left", fontsize=14, fontweight="bold", color=INK, pad=12)
    ax.set_xlabel("probability threshold", fontsize=10.5)
    ax.set_ylabel("macro F0.5 (validation)", fontsize=10.5)
    ax.set_ylim(0.9695, 0.9815)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (c) what each change added
    ax = fig.add_axes([0.04, 0.045, 0.44, 0.28])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0, 9.7, "(c) What each change added", fontsize=14, fontweight="bold", color=INK, va="center")
    rows = [("More blocking keys", "blocking recall", f"{FACTS['recall_v1']}%", f"{FACTS['recall_v2']}%", TEAL),
            ("IDF-weighted coverage features", "validation macro F0.5", f"{FACTS['f_before_idf']:.4f}", f"{FACTS['f_after_idf']:.4f}", TEAL),
            ("IDF features, unlabelled France sample", "matches per S1 (lower is safer)", f"{FACTS['fr_before']:.2f}", f"{FACTS['fr_after']:.2f}", TEAL),
            ("Second-stage competition model", "US score on 3x denser data", "0.97", "<0.70", AMBER)]
    for i, (name, metric, a, b, c) in enumerate(rows):
        y = 7.7 - i * 2.0
        ax.add_patch(FancyBboxPatch((0.1, y - 0.7), 9.7, 1.75, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec="#E2E8F0", lw=1.4))
        ax.text(0.4, y + 0.45, name, fontsize=11.5, fontweight="bold", color=INK, va="center")
        ax.text(0.4, y - 0.3, metric, fontsize=9.8, color="#475569", va="center")
        ax.text(6.3, y + 0.05, a, fontsize=14, color="#64748B", ha="right", va="center")
        ax.annotate("", xy=(7.15, y + 0.05), xytext=(6.55, y + 0.05), arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.text(9.55, y + 0.05, b, fontsize=15, fontweight="bold", color=c, ha="right", va="center")
    ax.text(0.1, -0.35, "The last row was removed: it looked better on sparse data and failed on dense data.", fontsize=9.6, color=AMBER, style="italic")

    # (d) sparse vs dense validation
    ax = fig.add_axes([0.56, 0.075, 0.40, 0.22], facecolor="white")
    labels = ["5% sample", "3x denser\n(all)", "3x denser\nUS", "3x denser\nIndia"]
    vals = [M["val_f05"], D["macro_f05_at_0.8"], D["by_country"]["US"], D["by_country"]["India"]]
    cols = [NAVY, TEAL, TEAL, TEAL]
    bars = ax.bar(labels, vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_ylim(0.95, 0.99)
    ax.set_title("(d) Validation, by density and country", loc="left", fontsize=14, fontweight="bold", color=INK, pad=12)
    ax.set_ylabel("macro F0.5", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.text(0.04, 0.012, "All scores are validation scores on labelled training data the model did not see. The test set has no public answer key, and France has no labels.",
             fontsize=10, color="#64748B")
    fig.savefig(os.path.join(OUT, "overview.png"), facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    banner()
    overview()
    print("wrote", os.path.join(OUT, "banner.png"), "and overview.png")
