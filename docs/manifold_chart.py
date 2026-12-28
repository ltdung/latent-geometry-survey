"""Draws the overview figure: data near a manifold, latent coordinates, decoded manifold."""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

OUT = Path(__file__).resolve().parent / "figures" / "manifold_chart.png"
INK, BLUE = "#162D43", "#0F4D92"


def surface(u, v):
    return u, v, 0.55 * np.sin(1.7 * u) + 0.35 * v ** 2


def main():
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 16, "text.color": INK, "pdf.fonttype": 42})
    rng = np.random.default_rng(3)
    u, v = rng.uniform(-1.5, 1.5, 420), rng.uniform(-1.1, 1.1, 420)
    colour = plt.cm.viridis((u + 1.5) / 3)
    x, y, z = surface(u, v)
    fig = plt.figure(figsize=(12, 4.0))
    data = fig.add_axes([0.0, 0.0, 0.34, 0.86], projection="3d")
    data.scatter(x, y, z + rng.normal(0, 0.06, len(z)), c=colour, s=9, depthshade=False)
    latent = fig.add_axes([0.41, 0.16, 0.19, 0.6])
    latent.scatter(u, v, c=colour, s=9)
    decoded = fig.add_axes([0.66, 0.0, 0.34, 0.86], projection="3d")
    gu, gv = np.meshgrid(np.linspace(-1.5, 1.5, 60), np.linspace(-1.1, 1.1, 40))
    decoded.plot_surface(*surface(gu, gv), facecolors=plt.cm.viridis((gu + 1.5) / 3), alpha=0.8,
                         rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)
    for c in np.linspace(-1.1, 1.1, 7):
        decoded.plot(*surface(gu[0], np.full(60, c)), color="white", lw=0.9, zorder=5)
    for c in np.linspace(-1.5, 1.5, 9):
        decoded.plot(*surface(np.full(40, c), gv[:, 0]), color="white", lw=0.9, zorder=5)
    for ax in (data, decoded):
        ax.view_init(elev=24, azim=-62)
        ax.set_box_aspect((1.5, 1.1, 0.8))
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.1, 1.1), zlim=(-0.7, 0.9), xticklabels=[], yticklabels=[], zticklabels=[])
        ax.tick_params(length=0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("#F4F7FA")
    latent.set(xticks=[], yticks=[], xlim=(-1.65, 1.65), ylim=(-1.25, 1.25), xlabel="$z_1$", ylabel="$z_2$")
    for centre, title in ((0.17, "Data near a manifold\n$x \\in \\mathbb{R}^D$"),
                          (0.50, "Latent coordinates\n$z = g(x) \\in \\mathbb{R}^d$"),
                          (0.83, "Learned manifold\n$\\mathcal{M} = f(\\mathcal{Z})$")):
        fig.text(centre, 0.97, title, ha="center", va="top", fontsize=17, fontweight="bold")
    for start, end, label in ((0.285, 0.365, "encoder $g$"), (0.615, 0.695, "decoder $f$")):
        fig.add_artist(FancyArrowPatch((start, 0.46), (end, 0.46), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=18, color=BLUE, lw=2))
        fig.text((start + end) / 2, 0.50, label, ha="center", va="bottom", color=BLUE, fontsize=15.5)
    fig.savefig(OUT, dpi=200, facecolor="white")
    if len(sys.argv) > 1:  # also write a vector copy, e.g. for the manuscript
        fig.savefig(sys.argv[1], facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
