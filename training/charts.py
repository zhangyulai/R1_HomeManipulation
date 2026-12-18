"""Render a static summary of the recorded run, with explicit curriculum changes."""

import json
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator

from training.policy import safe


def draw():
    data = json.loads(safe("outputs/reports/training_run.json").read_text())
    rows = data["records"]
    t = np.asarray([r["iteration"] for r in rows])
    level = np.asarray([r["level"] for r in rows])
    best = max(
        [r for r in rows if "validation" in r and r["level"] >= 5],
        key=lambda x: x["score"],
        default=None,
    )
    fig = Figure(figsize=(13.0, 8.1), dpi=150, facecolor="#f7f8fb")
    FigureCanvasAgg(fig)
    fig.text(
        0.065, 0.931, "R1    /    Residual locomotion", size=23, color="#102847", weight="bold"
    )
    fig.text(
        0.065,
        0.886,
        f"{data['steps']:,} control steps    •    {len(t)} PPO updates    •    50 Hz control    •    500 Hz physics",
        size=12,
        color="#415774",
    )
    if best:
        fig.text(
            0.955,
            0.91,
            f"Selected update   {best['iteration']}",
            ha="right",
            size=13,
            color="#00715c",
            weight="bold",
        )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.072, right=0.96, bottom=0.14, top=0.78, hspace=0.5, wspace=0.19)
    for ax, (key, label, ink, log) in zip(
        axes.flat,
        [
            ("mean_reward", "Mean reward per control step", "#184f9a", False),
            ("actor_update", "Actor parameter change  /  L2 norm", "#00715c", False),
            ("value_loss", "Critic loss  /  log scale", "#184f9a", True),
            ("kl", "Approximate KL divergence", "#00715c", False),
        ],
    ):
        ax.set_title(label, loc="left", color="#102847", pad=19, size=13, weight="bold")
        ax.set_facecolor("white")
        for idx in np.unique(level):
            steps = t[level == idx]
            if idx % 2 == 0:
                ax.axvspan(steps[0] - 0.5, steps[-1] + 0.5, color="#edf1f6", lw=0)
            ax.text(
                steps.mean(),
                1.035,
                str(idx),
                fontsize=9,
                color="#53677e",
                ha="center",
                transform=ax.get_xaxis_transform(),
            )
        if best:
            ax.axvline(best["iteration"], color="#23a38e", lw=1, ls="--")
        if log:
            ax.set_yscale("log")
        ax.plot(t, [r[key] for r in rows], lw=1.7, color=ink)
        ax.grid(axis="y", lw=0.6, color="#d7dfe8")
        ax.set_xlim(t[0] - 0.5, t[-1] + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors="#415774", pad=7)
    fig.text(
        0.072,
        0.065,
        "Horizontal axes show PPO updates. Numbers above each plot mark curriculum levels. Reward distributions change across levels.",
        size=10.5,
        color="#415774",
    )
    fig.savefig(safe("outputs/reports/training_curves.png"))


if __name__ == "__main__":
    draw()
