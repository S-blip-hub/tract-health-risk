"""Draw the three charts in figures/ from results/results.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, SOFT, GRID, MAIN, OTHER = "#1c2733", "#5d6b78", "#dfe4e8", "#0b6e78", "#b0793a"
plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 12, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": GRID, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 14})


def save(fig, name: str) -> None:
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    r = json.loads((HERE / "results/results.json").read_text())

    fig, ax = plt.subplots(figsize=(7.2, 4))
    x = [0] + [p["visited_%"] for p in r["reach"]]
    for key, colour, name in (("model_%", MAIN, "This risk score"), ("svi_%", OTHER, "CDC vulnerability index")):
        y = [0] + [p[key] for p in r["reach"]]
        ax.plot(x, y, color=colour, lw=2.5, marker="o", ms=5)
        ax.text(51, y[-1], name, color=colour, va="center", weight="bold")
    at = next(p for p in r["reach"] if p["visited_%"] == 20)
    ax.annotate(f"{at['model_%']:.0f}%", (20, at["model_%"]), (-10, 9), textcoords="offset points", color=MAIN, weight="bold", ha="center")
    ax.annotate(f"{at['svi_%']:.0f}%", (20, at["svi_%"]), (12, -16), textcoords="offset points", color=OTHER, weight="bold", ha="center")
    ax.set(xlim=(0, 50), ylim=(0, 103), xlabel="Share of tracts visited, riskiest first (%)", title="Share of the shortest-lived fifth of tracts reached (%)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "reach")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    life = r["life_by_risk_tenth"]
    ax.plot(range(1, 11), life, color=MAIN, lw=2.5, marker="o", ms=7)
    for i, move in ((0, (6, 12)), (4, (14, 11)), (9, (-6, -22))):
        ax.annotate(f"{life[i]:.1f} years", (i + 1, life[i]), move, textcoords="offset points", ha="center", weight="bold")
    ax.set(xticks=range(1, 11), xlim=(0.4, 10.6), ylim=(70, 86), xlabel="Risk score, from the lowest tenth of tracts (1) to the highest (10)", title="Real life expectancy at birth, by risk score")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "life_by_risk")

    top = r["drivers"][:10][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top], height=0.62, color=[OTHER if d["direction"] == "shorter" else MAIN for d in top])
    for i, d in enumerate(top):
        ax.text(d["importance"] + 0.003, i, f"{d['importance']:.2f}", va="center", color=SOFT)
    ax.text(0.215, 3.2, "Goes with shorter lives", color=OTHER, weight="bold", ha="right")
    ax.text(0.215, 2.3, "Goes with longer lives", color=MAIN, weight="bold", ha="right")
    ax.set(title="Ten measures the model relies on most", xlabel="Loss in R² when the measure is shuffled", xlim=(0, 0.24))
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "drivers")


if __name__ == "__main__":
    main()
