"""Crack histories in physical and log coordinates; bounds on finite and quadratic effects."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

navy, teal, clay, purple = "#172F45", "#027969", "#bd4e28", "#6c57a6"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#96a9b9",
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
fig, (ax, b, c) = plt.subplots(
    1, 3, figsize=(12.6, 3.85), layout="constrained", width_ratios=[0.94, 1.12, 1.08]
)
ax.set_title("Physical section", loc="left", color=navy, weight="bold")
b.set_title("Old path and common tip", loc="left", color=navy, weight="bold")
c.set_title("Finite and weak turns", loc="left", color=navy, weight="bold")
for r, f in [(np.exp(3), "#edf3f6"), (1, "white")]:
    ax.add_patch(plt.Circle((0, 0), r, fc=f, ec="#9bafbc"))
ax.set(xlim=(-21, 21), ylim=(-21, 21), aspect="equal")
ax.axis("off")
colors = [teal, clay, purple]
names = ["Single turn", "Two excursions", "Late reversal"]
x = np.linspace(1, 3, 481)
for n, (p, color, label) in enumerate(
    zip([[1, -1], [1, -1, 1, -1], [1, 1, 1, -1, -1, -1, -1, 1]], colors, names)
):
    angle = np.interp(
        x, np.linspace(1, 3, len(p) + 1), np.r_[0, np.cumsum(p)] * 2 / len(p)
    )
    z = np.exp(x + 1j * angle)
    style = ["-", "--", ":"][n]
    ax.plot(z.real, z.imag, lw=2.1, c=color, ls=style)
    b.plot(x, angle, lw=2.5, c=color, ls=style, label=label)
ax.plot([np.exp(0.1), np.e], [0, 0], lw=2.6, c=navy)
ax.scatter([np.exp(0.1)], [0], c=navy, s=17)
b.plot([0.1, 1], [0, 0], lw=2.6, c=navy)
b.scatter([0.1], [0], c=navy, s=20)
b.set(xlabel="Log radius", ylabel="Angle (radians)", xlim=(0, 3.06), ylim=(-0.42, 1.1))
b.legend(loc="upper left", frameon=False, fontsize=9)
for j, (lo, hi) in enumerate(
    [
        (0.09062, 0.091),
        (0.05091, 0.05161),
        (0.07462, 0.07511),
        (0.09563, 0.09579),
        (0.05408, 0.05435),
        (0.07886, 0.07896),
    ]
):
    pos = j % 3 + 0.5 * (j // 3 - 0.5)
    c.bar(pos, (lo + hi) / 2, 0.4, color=colors[j % 3], alpha=1 if j < 3 else 0.42)
    c.plot([pos, pos], [lo, hi], c=navy, lw=2)
c.set(
    xticks=range(3),
    xticklabels=["Single", "Two", "Late"],
    ylim=(0, 0.115),
    ylabel="Capacity correction",
)
c.text(0.04, 0.96, "Solid: D     Light: Q", transform=c.transAxes, va="top")
for node in (b, c):
    node.yaxis.grid(alpha=0.19)
fig.savefig("paths.png", dpi=200, bbox_inches="tight")
