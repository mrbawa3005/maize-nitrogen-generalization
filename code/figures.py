"""Draw the four figures of the manuscript at their printed size, from results/ and registers/.

    python code/figures.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from extract import DATA, ROOT
from models import MAIN

OUT = ROOT / "manuscript/figures"
BLUE, OCHRE, GREY, INK = "#1f5fa8", "#c0691c", "#8a929b", "#222222"
ONE, TWO = 83 / 25.4, 174 / 25.4                              # column and page width, inches
TESTS = {"shuffled": "Random", "area": "Spatial block", "country": "Country", "programme": "Trial programme"}
AXIS = "Reduction in MAE relative to the N curve (kg ha$^{-1}$)"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK})


def bare(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)


def letter(ax: plt.Axes, s: str, x: float, y: float = 1.0) -> None:
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


NON_COMMERCIAL = "IJOA5J|GKONUQ"        # both locations hold trials of these datasets only


def evidence() -> None:
    """Where the comparisons come from: map, and share of the weight by programme."""
    d = pd.read_pickle(DATA / "comparisons.pkl")
    p = d.groupby("place").agg(x=("longitude", "first"), y=("latitude", "first"), high=("evidence", lambda e: e.eq("verified").any()))
    p = p.drop(d.place[d.dataset_id.str.contains(NON_COMMERCIAL)].unique())        # their positions are not republished
    land = json.loads((ROOT / "evidence/africa_outline.json").read_text(encoding="utf8"))["countries"]
    fig = plt.figure(figsize=(TWO, 3.25))
    ax = fig.add_axes((0.005, 0.02, 0.50, 0.93))
    for name, rings in land.items():
        for r in rings:
            ax.fill(*np.array(r).T, facecolor="#efeee9" if name in set(d.country) else "white", edgecolor="#a9a9a4", lw=0.4)
    ax.scatter(p.x[~p.high], p.y[~p.high], s=11, marker="o", facecolor="none", edgecolor=BLUE, lw=0.75, zorder=3)
    ax.scatter(p.x[p.high], p.y[p.high], s=13, marker="^", facecolor=OCHRE, edgecolor="white", lw=0.3, zorder=4)
    names = {"Botswana": (22.9, -21.8), "Cameroon": (12.4, 6.6), "Ethiopia": (43.6, 6.0), "Kenya": (38.9, 1.8), "Lesotho": (32.3, -30.8), "Malawi": (38.0, -14.9),
             "Mali": (-3.5, 14.6), "Rwanda": (25.4, -2.9), "Tanzania": (41.8, -7.6), "Togo": (1.0, 4.9), "Zambia": (25.3, -13.6), "Zimbabwe": (30.4, -22.6)}
    assert set(names) == set(d.country)
    for n, (x, y) in names.items():
        ax.text(x, y, n, fontsize=7, ha="center", va="center", color="#444444")
    ax.set(xlim=(-9, 48.5), ylim=(-32.5, 17), xticks=[], yticks=[])
    ax.set_aspect(1 / np.cos(np.radians(8)))
    for s in ax.spines.values():
        s.set_edgecolor("#a9a9a4")
    ax.legend(handles=[Line2D([], [], lw=0, marker="^", ms=5, mfc=OCHRE, mec="white", mew=0.3, label="Higher-confidence contrast"),
                       Line2D([], [], lw=0, marker="o", ms=4, mfc="none", mec=BLUE, mew=0.8, label="Conditional contrasts only")],
              loc="lower left", frameon=False, handletextpad=0.3, borderaxespad=0.6)
    fig.text(0.005, 0.965, "(a)", fontsize=9, fontweight="bold", va="bottom")

    c = pd.read_csv(ROOT / "registers/evidence_by_programme.csv").set_index("programme")
    c = c.assign(total=c.sum(axis=1)).sort_values("total", ascending=False)
    top = c.head(7)
    rows = [*zip(top.index, top.verified, top.conditional),
            (f"{len(c) - 7} other programmes", *c.iloc[7:][["verified", "conditional"]].sum())]
    b = fig.add_axes((0.735, 0.13, 0.25, 0.82))
    for i, (_, v, k) in enumerate(rows):
        b.barh(-i, v, height=0.62, color=OCHRE)
        b.barh(-i, k, left=v, height=0.62, facecolor="#c9d9ec", edgecolor="none")
        b.text(v + k + 0.9, -i, f"{v + k:.1f}", va="center", fontsize=7.5)
    label = {"RKUMXB: Tilahun: et al.: ARARI Proc 2007": "Tilahun et al. 2007"}
    b.set(yticks=[-i for i in range(len(rows))], yticklabels=[label.get(n, n) for n, *_ in rows], xlim=(0, 52), xlabel="Share of location weight (%)")
    bare(b)
    b.legend(handles=[Patch(color=OCHRE, label="Higher confidence"), Patch(color="#c9d9ec", label="Conditional")], frameon=False, loc="lower right", handlelength=1.1, borderaxespad=0.1)
    fig.text(0.525, 0.965, "(b)", fontsize=9, fontweight="bold", va="bottom")
    save(fig, "evidence")


def response() -> None:
    """Observed gain by class of nitrogen rate and the fitted curve."""
    r = pd.read_csv(ROOT / "registers/gain_by_rate.csv")
    g = pd.read_csv(ROOT / "registers/description.csv").set_index("quantity").value
    fig, ax = plt.subplots(figsize=(ONE, 2.75))
    ax.axhline(0, color=INK, lw=0.6)
    ax.vlines(r.mean_rate, r.q10 / 1000, r.q90 / 1000, color=GREY, lw=0.9)
    ax.vlines(r.mean_rate, r.q25 / 1000, r.q75 / 1000, color=GREY, lw=5)
    ax.plot(r.mean_rate, r["median"] / 1000, "o", ms=4.5, mfc="white", mec=INK, mew=1)
    x = np.linspace(0, g.rate_max, 200)
    ax.plot(x, (g.curve_a * x + g.curve_b * x ** 2) / 1000, color=BLUE, lw=1.6)
    for m, n in zip(r.mean_rate, r.comparisons):
        ax.text(m, 4.95, f"{n:,}", ha="center", fontsize=7)
    ax.text(0, 4.95, "n", fontsize=7, ha="center", style="italic")
    ax.set(xlim=(-8, 235), ylim=(-0.8, 5.3), xticks=range(0, 241, 60), xlabel="Nitrogen rate (kg N ha$^{-1}$)", ylabel="Yield gain from nitrogen (t ha$^{-1}$)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="Fitted N curve"), Line2D([], [], lw=0, marker="o", ms=4.5, mfc="white", mec=INK, label="Median"),
                       Line2D([], [], color=GREY, lw=5, label="25–75%"), Line2D([], [], color=GREY, lw=0.9, label="10–90%")],
              frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93), handlelength=1.3, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    save(fig, "response")


def ranges(ax: plt.Axes, y: float, r: pd.Series, colour: str, marker: str, face: str) -> None:
    """Thick bar: map squares. Thin bar with end ticks: programmes."""
    ax.plot([r.programme_low, r.programme_high], [y, y], color=colour, lw=0.8, marker="|", ms=5, mew=0.8)
    ax.plot([r.square_low, r.square_high], [y, y], color=colour, lw=2.6, solid_capstyle="butt")
    ax.plot(r.reduction, y, marker, ms=4.6, mfc=face, mec=colour, mew=1.1)


RANGE_KEY = [Line2D([], [], color="#555555", lw=2.6, solid_capstyle="butt", label="95% interval, map squares"),
             Line2D([], [], color="#555555", lw=0.8, marker="|", ms=5, mew=0.8, label="95% interval, programmes")]


def main_result() -> None:
    m = pd.read_csv(ROOT / "results/metrics.csv")
    m = m[m.model == MAIN].set_index(["analysis", "scheme"])
    fig, ax = plt.subplots(figsize=(ONE, 2.95))
    for i, test in enumerate(TESTS):
        ranges(ax, -i + 0.17, m.loc[("eligible", test)], BLUE, "s", BLUE)
        open_mark = test == "programme"
        ranges(ax, -i - 0.17, m.loc[("verified", test)], OCHRE, "^", "white" if open_mark else OCHRE)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set(yticks=[-i for i in range(4)], yticklabels=[TESTS[t].replace(" ", "\n") for t in TESTS], ylim=(-3.5, 0.5), xlim=(-310, 480), xticks=range(-200, 401, 200))
    ax.set_xlabel(AXIS, x=0.42)
    bare(ax)
    fig.legend(handles=[Line2D([], [], lw=0, marker="s", ms=4.6, color=BLUE, label="All eligible"), Line2D([], [], lw=0, marker="^", ms=4.6, color=OCHRE, label="Higher confidence"), *RANGE_KEY],
               frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handletextpad=0.5, labelspacing=0.25)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.895))
    save(fig, "main_result")


SENSITIVITY = {"eligible": "Main analysis", "verified": "Higher-confidence contrasts only", "eligible, scored on verified": "Trained on all, scored on higher confidence",
               "no suspected copies": "Suspected duplicates excluded", "probable copies put back": "Probable duplicates retained", "without calculated replicates": "Rwandan trials excluded",
               "without FAO": "FAO programme excluded", "potassium known": "Potassium rate known", "moisture as reported": "Yields as reported",
               "unstated moisture taken as dry": "Unstated moisture taken as dry", "programme and file held out": "Programme and source file held out"}
LATE = {"without calculated replicates", "probable copies put back"}


def exploratory(analysis: str, test: str) -> bool:
    return analysis in LATE or (analysis, test) == ("verified", "programme")


def sensitivity() -> None:
    m = pd.read_csv(ROOT / "results/metrics.csv")
    m = m[m.model == MAIN].set_index(["analysis", "scheme"])
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.95), sharey=True)
    for s, ax, test in zip("abc", axes, ["area", "country", "programme"]):
        for i, a in enumerate(SENSITIVITY):
            if a.startswith("programme and") and test != "programme":
                continue                                       # differs from the main analysis in this test only
            first, late = i == 0, exploratory(a, test)
            ranges(ax, -i, m.loc[(a, test)], BLUE if first else GREY, "s" if first else "D" if late else "o", BLUE if first else "white" if late else GREY)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_title(TESTS[test], loc="center")
        letter(ax, s, 0.0, 1.02)
        ax.set(xlim=(-500, 330), xticks=[-400, -200, 0, 200])
        bare(ax)
    axes[0].set(yticks=[-i for i in range(len(SENSITIVITY))], yticklabels=list(SENSITIVITY.values()))
    axes[1].set_xlabel(AXIS)
    fig.legend(handles=[*RANGE_KEY, Line2D([], [], lw=0, marker="o", ms=4.6, color=GREY, label="Specified in the protocol"),
                        Line2D([], [], color=GREY, lw=0, marker="D", ms=4.4, mfc="white", mew=1.1, label="Exploratory")],
               frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.55, 1.0), columnspacing=1.8)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.93))
    save(fig, "sensitivity")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (evidence, response, main_result, sensitivity):
        draw()
