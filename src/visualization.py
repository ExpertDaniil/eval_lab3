"""Две проекции трёхмерного фронта и сравнение парных запусков."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import metrics
from .search import METHODS

NAVY, TEAL, ORANGE = "#1C3550", "#00776D", "#B8441B"


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#DFE6EF", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#AEBBCC")
    ax.tick_params(colors=NAVY, labelsize=9)


def plot_front(feasible, reference, selected, results, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    seed, first = next(iter(results["nsga2"].items()))
    confirmed = {k: v for k, v in first.front.items() if k in reference}
    for j, ax in enumerate(axes):
        style(ax)
        scale = (1000, 1)[j]
        for points, color, size, label in [
            (feasible, "#DFE5EB", 9, "Допустимые сборки"),
            (reference, "#8298B3", 15, "Точный фронт"),
            (confirmed, TEAL, 17, f"Найдены NSGA-II на точном фронте, seed {seed}"),
        ]:
            if points:
                arr = np.array(list(points.values()))
                ax.scatter(arr[:, j] / scale, -arr[:, 2], s=size, color=color,
                           edgecolors="none", label=label)
        for i, key in enumerate(selected.values(), 1):
            value = reference[key]
            ax.text(value[j] / scale, -value[2], str(i), ha="center", va="center",
                    color="white", fontsize=8, weight="bold",
                    bbox=dict(boxstyle="circle,pad=0.33", fc=ORANGE, ec="white"))
        ax.set_xlabel(["Цена, тыс. руб.", "Расход за 1000 часов, кВт·ч"][j], color=NAVY)
        ax.margins(0.09)
    axes[0].set_ylabel("Производительность, баллы", color=NAVY)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.78, bottom=0.22, wspace=0.15)
    fig.suptitle("Фронт Парето по трём критериям", fontsize=15, color=NAVY,
                 weight="bold", y=0.97)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.91), frameon=False, markerscale=1.6)
    fig.text(0.5, 0.04, "        ".join(f"{i}   {s}" for i, s in enumerate(selected, 1)),
             ha="center", color=ORANGE, weight="bold", fontsize=10)
    fig.savefig(out / "pareto.png", dpi=125)
    plt.close(fig)


def plot_runs(results, reference, out):
    fig, ax = plt.subplots(figsize=(10.5, 4.2), layout="constrained")
    style(ax)
    seeds = list(results["nsga2"])
    x = np.arange(len(seeds))
    data = [[metrics(r, reference)[4] for r in results[m].values()] for m in METHODS]
    ax.vlines(x, data[0], data[1], colors="#ABBED2", lw=2)
    for (m, label), vals, color, marker in zip(METHODS.items(), data, [TEAL, ORANGE], ["o", "D"]):
        ax.scatter(x, vals, s=49, marker=marker, color=color, zorder=3,
                   label=f"{label}   ·   среднее {np.mean(vals):.2f} %")
    step = max(1, len(seeds) // 20)
    ax.set_xticks(x[::step], seeds[::step])
    ax.set(xlabel="Seed запуска", ylabel="Покрытие точного фронта, %")
    ax.margins(y=0.1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2)
    fig.savefig(out / "coverage.png", dpi=125)
    plt.close(fig)
