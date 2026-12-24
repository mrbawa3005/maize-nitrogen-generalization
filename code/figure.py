"""Draw figure1 (PNG and PDF) from results/metrics.csv and the recorded exam.

    python code/figure.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RULE, MAIN = "N curve (simple rule)", "forest: + location"
ROWS = [("shuffled", "Shuffled rows"), ("area", "New area"), ("country", "New country"), ("programme", "New trial programme")]


def signed(x: float) -> str:
    return f"{x:+.0f}".replace("-", "\u2212")


def read_rows() -> list[tuple[str, float, float, float, float, float]]:
    """Label, MAE of the rule, MAE of the forest, reduction, and its 95% range (kg/ha)."""
    with open(ROOT / "results/metrics.csv", encoding="utf8") as f:
        m = {(r["scheme"], r["model"]): r for r in csv.DictReader(f)}
    rows = []
    for key, label in ROWS:
        r = m[key, MAIN]
        rows.append((label, float(m[key, RULE]["mae"]), *(float(r[c]) for c in ("mae", "mae_reduction", "square_low", "square_high"))))
    exam = json.loads((ROOT / "results/exam_nigeria_recorded.json").read_text(encoding="utf8"))["models"]
    r = exam[MAIN]
    rows.append(("Nigeria (sealed, one run)", exam[RULE]["mae"], r["mae"], r["mae_reduction"], r["square_low"], r["square_high"]))
    return rows


def main() -> None:
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 10.5,  # bundled with matplotlib
                          "axes.linewidth": 0.7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    fig.subplots_adjust(left=0.26, right=0.61, top=0.84, bottom=0.21)
    y = [5.2, 4.2, 3.2, 2.2, 0.9]
    ax.axvline(0, color="black", lw=0.7)
    ax.axhline(1.55, color="0.6", lw=0.6, ls=(0, (4, 3)))
    for yi, (label, rule, forest, gain, low, high) in zip(y, read_rows()):
        ax.errorbar(gain, yi, xerr=[[gain - low], [high - gain]], fmt="s", ms=5, color="black", lw=1, capsize=3, capthick=1,
                    mfc="white" if label == "Shuffled rows" else "black")
        place = dict(transform=ax.get_yaxis_transform(), va="center")
        ax.text(-0.72, yi, label, ha="left", **place)
        ax.text(1.17, yi, f"{rule:,.0f}", ha="right", **place)
        ax.text(1.37, yi, f"{forest:,.0f}", ha="right", **place)
        ax.text(1.44, yi, f"{signed(gain)} ({signed(low)}, {signed(high)})", ha="left", **place)
    head = dict(transform=ax.transAxes, va="bottom", fontweight="bold")
    ax.text(-0.72, 1.03, "Test data", ha="left", **head)
    ax.text(1.17, 1.03, "Curve\nMAE", ha="right", **head)
    ax.text(1.37, 1.03, "Forest\nMAE", ha="right", **head)
    ax.text(1.44, 1.03, "Reduction in MAE\n(95% range)", ha="left", **head)
    ax.set(xlim=(-350, 350), ylim=(0.3, 5.95), yticks=[], xticks=[-300, -150, 0, 150, 300])
    ax.set_xlabel("Reduction in mean absolute error (kg/ha)")
    ax.text(-20, 5.62, "curve better", ha="right", fontsize=9, style="italic")
    ax.text(20, 5.62, "forest better", ha="left", fontsize=9, style="italic")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.savefig(ROOT / "figure1.png", dpi=300)
    fig.savefig(ROOT / "figure1.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
