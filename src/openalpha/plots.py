"""Plain charts in one style. Colours are a colour-blind-safe set, used in a fixed order."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = (BLUE, ORANGE, AQUA)


def _axes(title: str, note: str = "", size=(9, 4)):
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE, layout="constrained")
    ax.set_facecolor(SURFACE)
    ax.set_title(title + (f"\n" if note else ""), loc="left", color=INK, fontsize=12, fontweight="bold")
    if note:
        ax.text(0, 1.02, note, transform=ax.transAxes, color=SOFT, fontsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def lines(data: pd.DataFrame, title: str, note: str = "", percent: bool = False, zero: bool = True):
    """Up to three lines, each named at its right-hand end and in a legend."""
    assert data.shape[1] <= 3, "more than three lines: split the chart"
    fig, ax = _axes(title, note)
    last = data.ffill().iloc[-1]
    gap = 0.055 * ((data.max().max() - data.min().min()) or 1)
    places, previous = {}, None
    for name in last.sort_values().index:                      # keep the end labels apart
        y = last[name] if previous is None else max(last[name], previous + gap)
        places[name] = previous = y
    for color, name in zip(SERIES, data):
        ax.plot(data.index, data[name], color=color, linewidth=2, label=name)
        if data.shape[1] > 1:
            ax.annotate(name, (data.index[-1], places[name]), xytext=(8, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9.5, annotation_clip=False)
    if zero:
        ax.axhline(0, color=SOFT, linewidth=0.8)
    if data.shape[1] > 1:
        ax.legend(frameon=False, labelcolor=SOFT, fontsize=9.5, loc="upper left")
    if percent:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.margins(x=0.01)
    return fig


def bars(data: pd.Series, title: str, note: str = "", fmt: str = "{:.2f}", size=(9, 3.6)):
    """One series, so one colour; every bar carries its value."""
    fig, ax = _axes(title, note, size)
    drawn = ax.bar([str(i) for i in data.index], data.values, color=BLUE, width=0.62)
    ax.bar_label(drawn, [fmt.format(v) for v in data.values], padding=3, color=INK, fontsize=9.5)
    ax.axhline(0, color=SOFT, linewidth=0.8)
    ax.margins(y=0.16)
    ax.set_yticks([])
    ax.grid(False)
    return fig


def heatmap(table: pd.DataFrame, title: str, note: str = "", mark: tuple | None = None, size=(6.4, 3.4)):
    """One hue, light to dark; the numbers are printed, so colour is never the only cue."""
    from matplotlib.colors import LinearSegmentedColormap

    fig, ax = _axes(title, note, size)
    ax.grid(False)
    ramp = LinearSegmentedColormap.from_list("blue", ["#eaf2fc", BLUE, "#123f73"])
    low, high = float(table.min().min()), float(table.max().max())
    ax.imshow(table.values, cmap=ramp, vmin=min(low, 0), vmax=high, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            dark = (v - min(low, 0)) / ((high - min(low, 0)) or 1) > 0.45
            chosen = mark == (table.index[i], table.columns[j])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=SURFACE if dark else INK,
                    fontsize=10, fontweight="bold" if chosen else "normal")
            if chosen:
                ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92, fill=False, edgecolor=SURFACE, linewidth=2.5))
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel(table.columns.name or "", color=SOFT)
    ax.set_ylabel(table.index.name or "", color=SOFT)
    ax.spines["bottom"].set_visible(False)
    return fig


def density(x: pd.Series, y: pd.Series, title: str, note: str = "", xlabel: str = "", ylabel: str = "", span=(-1.5, 1.25),
            mark: tuple[float, float, str] | None = None, size=(6.6, 5)):
    """Thousands of points as shaded cells: darker = more of them."""
    from matplotlib.colors import LinearSegmentedColormap

    fig, ax = _axes(title, note, size)
    ramp = LinearSegmentedColormap.from_list("blue", ["#dbe9fb", BLUE, "#123f73"])
    cells = ax.hexbin(x, y, gridsize=44, extent=(*span, *span), mincnt=1, cmap=ramp, bins="log", linewidths=0.2)
    ax.axhline(0, color=SOFT, linewidth=0.8)
    ax.axvline(0, color=SOFT, linewidth=0.8)
    if mark:
        ax.plot(mark[0], mark[1], "o", color=ORANGE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(mark[2], mark[:2], xytext=(0, 12), textcoords="offset points", ha="center", color=INK, fontsize=9.5)
    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_xlabel(xlabel, color=SOFT)
    ax.set_ylabel(ylabel, color=SOFT)
    bar = fig.colorbar(cells, ax=ax, shrink=0.7)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=SOFT, length=0, labelsize=8.5)
    bar.set_label("combinations", color=SOFT, fontsize=9)
    return fig


def histogram(values, title: str, note: str = "", xlabel: str = "", mark: tuple[float, str] | None = None, size=(8, 3.6)):
    """How values are spread, with one of interest marked."""
    fig, ax = _axes(title, note, size)
    ax.hist(values, bins=28, color=BLUE, edgecolor=SURFACE, linewidth=1.2)
    if mark:
        ax.axvline(mark[0], color=ORANGE, linewidth=2)
        ax.annotate(mark[1], (mark[0], 1), xycoords=("data", "axes fraction"), xytext=(-8, -12), textcoords="offset points",
                    ha="right", color=INK, fontsize=9.5)
    ax.set_xlabel(xlabel, color=SOFT)
    return fig
