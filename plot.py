"""
plot.py - draw the figures used in the README from the saved results.

    python plot.py      # reads results/*.json, writes assets/loss_curve.png and assets/ablation.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def loss_curve(path="results/train_cpu.json", out="assets/loss_curve.png"):
    with open(path) as f:
        run = json.load(f)
    hist = run["history"]
    steps = [h["iter"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for key, color, name in (("train", BLUE, "train"), ("val", ORANGE, "validation")):
        ys = [h[key] for h in hist]
        ax.plot(steps, ys, color=color, linewidth=2, solid_capstyle="round")
        ax.annotate(f"{name} {ys[-1]:.2f}", (steps[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_xlim(0, steps[-1])
    ax.set_ylim(1.0, None)
    params = run["params"] / 1e6
    ax.set_title(f"cpu preset: {params:.2f}M parameters, Tiny Shakespeare", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def ablation(path="results/ablation.json", out="assets/ablation.png"):
    with open(path) as f:
        rows = json.load(f)["results"]
    labels = [r["description"] for r in rows][::-1]
    vals = [r["val_loss"] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.scatter(vals, range(len(vals)), s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (v, i), xytext=(9, 0), textcoords="offset points", va="center", color=INK,
                    fontsize=9)
    ax.set_yticks(range(len(vals)), labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(vals) - 0.08, max(vals) + 0.1)
    ax.set_xlabel("validation loss after 5000 steps (lower is better)")
    fig.suptitle("Each idea from the lecture, added one at a time", x=0.015, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    loss_curve()
    ablation()
    print("wrote assets/loss_curve.png and assets/ablation.png")
