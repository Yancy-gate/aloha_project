"""
附录 B-14：Matplotlib 统一样式（不使用 seaborn）

功能: 统一字体、字号、DPI、配色与 save_figure；供 03/05/08/10/11 等脚本调用。
用法: from plot_style import apply_plot_style, save_figure, COLORS
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

# Reproducible palette (matplotlib tab10)
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]

FONT_TITLE = 14
FONT_LABEL = 12
FONT_LEGEND = 10
FONT_TICK = 10
DPI = 150


def apply_plot_style():
    """Apply shared rcParams once per process (call at script start)."""
    mpl.rcParams.update(
        {
            "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.titlesize": FONT_TITLE,
            "axes.labelsize": FONT_LABEL,
            "legend.fontsize": FONT_LEGEND,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
        }
    )


def color_palette(n):
    """Return n distinct colors (matplotlib-only)."""
    if n <= len(COLORS):
        return COLORS[:n]
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


def style_axes(ax, xlabel=None, ylabel=None, title=None, legend=True):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_LABEL)
    if title:
        ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(True, alpha=0.3)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=FONT_LEGEND)


def save_figure(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
