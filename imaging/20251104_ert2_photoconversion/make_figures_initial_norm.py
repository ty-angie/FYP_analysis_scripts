import os
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


LINKER_ORDER = ["GS", "GC", "GFP", "D3"]
LINKER_DISPLAY = {
    "GS": "Short\nflexible",
    "GFP": "Short\nNLS",
    "GC": "Long\nflexible",
    "D3": "Long\nsemi-rigid",
}
EXCLUDED_FOVS = {("GFP", "FOV2")}
LINKER_COLORS = {
    "GS": "#0072B2",
    "GC": "#009E73",
    "GFP": "#E69F00",
    "D3": "#CC79A7",
}
GREEN_PRE = "#8ecae6"
GREEN_POST = "#0072B2"
RED_PRE = "#F39B3D"
RED_POST = "#A64B16"
DOT = "#1a1a1a"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEFAULT_FIGURES_DIR = os.path.join(BASE_DIR, "figures")
TWO_PANEL_FIGSIZE = (15.5, 6.2)
REPORT_SUPTITLE_SIZE = 26
REPORT_TITLE_SIZE = 22
REPORT_LABEL_SIZE = 20
REPORT_TICK_SIZE = 18
REPORT_LEGEND_SIZE = 17


def linker_sort_key(linker):
    try:
        return LINKER_ORDER.index(linker)
    except ValueError:
        return len(LINKER_ORDER), linker


def setup(figures_dir):
    os.makedirs(figures_dir, exist_ok=True)
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.linestyle": "--",
            "grid.color": "#d9d9d9",
            "grid.alpha": 0.7,
            "axes.linewidth": 1.0,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 600,
        }
    )


def save(fig, figures_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figures_dir, f"{name}.{ext}"), bbox_inches=None)
    plt.close(fig)
    print(f"saved {name}")


def bar_with_points(ax, x, vals, color, width=0.58):
    vals = pd.Series(vals).dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return np.nan
    mean = vals.mean()
    sd = vals.std(ddof=1) if vals.size > 1 else 0.0
    ax.bar(x, mean, width, color=color, alpha=0.88, edgecolor="white", linewidth=0.7, zorder=3)
    ax.errorbar(x, mean, yerr=sd, fmt="none", color="#333333", lw=1.15, capsize=3.5, capthick=1.15, zorder=4)
    rng = np.random.default_rng(42 + int(x))
    jitter = rng.uniform(-width * 0.25, width * 0.25, vals.size)
    ax.scatter(x + jitter, vals, s=30, color=DOT, edgecolors="white", linewidths=0.35, alpha=0.9, zorder=5)
    return mean


def paired_bar_with_points(ax, x, pre_vals, post_vals, pre_color, post_color, width=0.34):
    pre_vals = pd.Series(pre_vals).dropna().to_numpy(dtype=float)
    post_vals = pd.Series(post_vals).dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(123 + int(x))
    for offset, vals, color in [(-width / 2, pre_vals, pre_color), (width / 2, post_vals, post_color)]:
        if vals.size == 0:
            continue
        mean = vals.mean()
        sd = vals.std(ddof=1) if vals.size > 1 else 0.0
        ax.bar(x + offset, mean, width, color=color, alpha=0.92, edgecolor="white", linewidth=0.6, zorder=3)
        ax.errorbar(x + offset, mean, yerr=sd, fmt="none", color="#333333", lw=1.15, capsize=3, capthick=1.15, zorder=4)
        jitter = rng.uniform(-width * 0.18, width * 0.18, vals.size)
        ax.scatter(x + offset + jitter, vals, s=22, color=DOT, edgecolors="white", linewidths=0.35, alpha=0.9, zorder=5)


def box_with_points(ax, x, vals, color, width=0.52):
    vals = pd.Series(vals).dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return
    bp = ax.boxplot(
        [vals],
        positions=[x],
        widths=width,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        zorder=3,
        boxprops=dict(facecolor=color, edgecolor="#2b2b2b", linewidth=1.1, alpha=0.72),
        medianprops=dict(color="#111111", linewidth=1.4),
        whiskerprops=dict(color="#333333", linewidth=1.1),
        capprops=dict(color="#333333", linewidth=1.1),
    )
    rng = np.random.default_rng(900 + int(x * 10))
    jitter = rng.uniform(-width * 0.22, width * 0.22, vals.size)
    ax.scatter(x + jitter, vals, s=28, color=DOT, edgecolors="white", linewidths=0.35, alpha=0.9, zorder=5)


def dotplot_values(ax, x, vals, color, width=0.48):
    vals = pd.Series(vals).dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return
    rng = np.random.default_rng(1700 + int(x * 10))
    jitter = rng.uniform(-width * 0.35, width * 0.35, vals.size)
    ax.scatter(
        x + jitter,
        vals,
        s=44,
        color=color,
        edgecolors="none",
        linewidths=0,
        alpha=0.95,
        zorder=5,
    )
    mean = vals.mean()
    ax.plot([x - width * 0.34, x + width * 0.34], [mean, mean], color=color, lw=2.2, zorder=6)


def paired_box_with_points(ax, x, pre_vals, post_vals, pre_color, post_color, width=0.28):
    pre_vals = pd.Series(pre_vals).dropna().to_numpy(dtype=float)
    post_vals = pd.Series(post_vals).dropna().to_numpy(dtype=float)
    box_with_points(ax, x - width / 1.8, pre_vals, pre_color, width=width)
    box_with_points(ax, x + width / 1.8, post_vals, post_color, width=width)


def paired_dotplot(ax, x, pre_vals, post_vals, pre_color, post_color, width=0.34):
    pre_vals = pd.Series(pre_vals).dropna().to_numpy(dtype=float)
    post_vals = pd.Series(post_vals).dropna().to_numpy(dtype=float)
    n = min(pre_vals.size, post_vals.size)
    if n == 0:
        return
    pre_vals = pre_vals[:n]
    post_vals = post_vals[:n]
    x_pre = x - width / 2
    x_post = x + width / 2
    for pre, post in zip(pre_vals, post_vals):
        ax.plot([x_pre, x_post], [pre, post], color="#6b6b6b", lw=0.9, alpha=0.55, zorder=3)
    ax.scatter(
        np.full(n, x_pre),
        pre_vals,
        s=34,
        color=pre_color,
        edgecolors="none",
        linewidths=0,
        alpha=0.95,
        zorder=5,
    )
    ax.scatter(
        np.full(n, x_post),
        post_vals,
        s=34,
        color=post_color,
        edgecolors="none",
        linewidths=0,
        alpha=0.95,
        zorder=5,
    )
    ax.scatter(
        [x_pre],
        [pre_vals.mean()],
        s=92,
        marker="_",
        color=pre_color,
        linewidths=2.2,
        zorder=7,
    )
    ax.scatter(
        [x_post],
        [post_vals.mean()],
        s=92,
        marker="_",
        color=post_color,
        linewidths=2.2,
        zorder=7,
    )


def finalise_axis(ax, xs, labels, ylabel, title, zero_line=False):
    ax.set_xticks(xs)
    ax.set_xticklabels([LINKER_DISPLAY.get(label, label) for label in labels], rotation=0, ha="center")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=8)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
    ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0, color="#777777", lw=0.8, ls="--", zorder=2)
    else:
        ax.set_ylim(bottom=0)


def style_report_axis(ax):
    ax.title.set_fontsize(REPORT_TITLE_SIZE)
    ax.xaxis.label.set_size(REPORT_LABEL_SIZE)
    ax.yaxis.label.set_size(REPORT_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=REPORT_TICK_SIZE)


def make_metric_bars(fov_df, linkers, figures_dir):
    metrics = [
        ("green_decrease", "Green Loss", "Green Loss", True),
        (
            "red_increase_initial_norm",
            "Initial-Normalized Red Gain",
            "Initial-Normalized Red Gain",
            True,
        ),
    ]
    xs = np.arange(len(linkers))
    fig, axes = plt.subplots(1, 2, figsize=TWO_PANEL_FIGSIZE, facecolor="white")
    fig.suptitle("PHOCl-Cas9 Photoconversion Metrics", fontweight="bold", fontsize=16, y=1.04)
    for ax, (col, ylabel, title, zero_line) in zip(axes, metrics):
        for i, linker in enumerate(linkers):
            color = LINKER_COLORS.get(linker, "#777777")
            vals = fov_df.loc[fov_df["linker"] == linker, col]
            bar_with_points(ax, i, vals, color)
        finalise_axis(ax, xs, linkers, ylabel, title, zero_line=zero_line)
    fig.tight_layout()
    save(fig, figures_dir, "fig1_linker_metric_bars")


def make_metric_boxplots(fov_df, linkers, figures_dir):
    metrics = [
        ("green_decrease", "Green Loss", "Green Loss", True),
        (
            "red_increase_initial_norm",
            "Initial-Normalized Red Gain",
            "Initial-Normalized Red Gain",
            True,
        ),
    ]
    xs = np.arange(len(linkers))
    fig, axes = plt.subplots(1, 2, figsize=TWO_PANEL_FIGSIZE, facecolor="white")
    fig.suptitle("PHOCl-Cas9 Photoconversion Metrics", fontweight="bold", fontsize=16, y=1.04)
    for ax, (col, ylabel, title, zero_line) in zip(axes, metrics):
        for i, linker in enumerate(linkers):
            color = LINKER_COLORS.get(linker, "#777777")
            vals = fov_df.loc[fov_df["linker"] == linker, col]
            box_with_points(ax, i, vals, color)
        finalise_axis(ax, xs, linkers, ylabel, title, zero_line=zero_line)
    fig.tight_layout()
    save(fig, figures_dir, "fig1_boxplot_linker_metrics")


def make_metric_dotplots(fov_df, linkers, figures_dir):
    metrics = [
        ("green_decrease", "(G_pre - G_post) / G_pre", "Green Loss", True),
        (
            "red_increase_initial_norm",
            "(R_post - R_pre) / (G_pre + R_pre)",
            "Initial-Normalized Red Gain",
            True,
        ),
    ]
    xs = np.arange(len(linkers))
    fig, axes = plt.subplots(1, 2, figsize=TWO_PANEL_FIGSIZE, facecolor="white")
    fig.suptitle("Prime Conversion Metrics - FOV Dot Plots", fontweight="bold", fontsize=REPORT_SUPTITLE_SIZE, y=1.04)
    for ax, (col, ylabel, title, zero_line) in zip(axes, metrics):
        for i, linker in enumerate(linkers):
            vals = fov_df.loc[fov_df["linker"] == linker, col]
            dotplot_values(ax, i, vals, LINKER_COLORS.get(linker, "#777777"))
        finalise_axis(ax, xs, linkers, ylabel, title, zero_line=zero_line)
        style_report_axis(ax)
    fig.tight_layout(w_pad=3.2, rect=(0, 0, 1, 0.92))
    save(fig, figures_dir, "fig1_dotplot_linker_metrics")


def make_raw_intensity_bars(df, linkers, figures_dir):
    xs = np.arange(len(linkers))
    fig, axes = plt.subplots(1, 2, figsize=TWO_PANEL_FIGSIZE, facecolor="white")
    fig.suptitle("Raw Channel Intensities - Pre vs Post Photoconversion", fontweight="bold", fontsize=13, y=1.04)

    for i, linker in enumerate(linkers):
        sub = df[df["linker"] == linker]
        paired_bar_with_points(
            axes[0],
            i,
            sub["pre_green"],
            sub["post_green"],
            GREEN_PRE,
            GREEN_POST,
        )
        paired_bar_with_points(
            axes[1],
            i,
            sub["pre_red"],
            sub["post_red"],
            RED_PRE,
            RED_POST,
        )

    axes[0].set_title("Green channel", fontweight="bold", pad=8)
    axes[0].set_ylabel("Mean intensity (BG-subtracted a.u.)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([LINKER_DISPLAY.get(linker, linker) for linker in linkers], rotation=0, ha="center")
    axes[0].yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))

    axes[1].set_title("Red channel", fontweight="bold", pad=8)
    axes[1].set_ylabel("Mean intensity (BG-subtracted a.u.)")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([LINKER_DISPLAY.get(linker, linker) for linker in linkers], rotation=0, ha="center")
    axes[1].yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))

    green_handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=GREEN_PRE, markeredgecolor="none", markersize=8, label="Pre-PC (green)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=GREEN_POST, markeredgecolor="none", markersize=8, label="Post-PC (green)"),
    ]
    red_handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=RED_PRE, markeredgecolor="none", markersize=8, label="Pre-PC (red)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=RED_POST, markeredgecolor="none", markersize=8, label="Post-PC (red)"),
    ]
    axes[0].legend(handles=green_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    axes[1].legend(handles=red_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    for ax in axes:
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=3.2)
    save(fig, figures_dir, "fig0_raw_pre_post_intensities")


def make_raw_intensity_boxplots(df, linkers, figures_dir):
    xs = np.arange(len(linkers))
    fig, axes = plt.subplots(1, 2, figsize=TWO_PANEL_FIGSIZE, facecolor="white")
    fig.suptitle("Raw Channel Intensities - Pre vs Post Photoconversion", fontweight="bold", fontsize=REPORT_SUPTITLE_SIZE, y=1.04)

    for i, linker in enumerate(linkers):
        sub = df[df["linker"] == linker].sort_values("fov")
        paired_dotplot(axes[0], i, sub["pre_green"], sub["post_green"], GREEN_PRE, GREEN_POST)
        paired_dotplot(axes[1], i, sub["pre_red"], sub["post_red"], RED_PRE, RED_POST)

    axes[0].set_title("Green channel", fontweight="bold", pad=8)
    axes[0].set_ylabel("Mean intensity (BG-subtracted a.u.)")
    axes[1].set_title("Red channel", fontweight="bold", pad=8)
    axes[1].set_ylabel("Mean intensity (BG-subtracted a.u.)")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels([LINKER_DISPLAY.get(linker, linker) for linker in linkers], rotation=0, ha="center")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
        ax.set_axisbelow(True)
        style_report_axis(ax)

    green_handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=GREEN_PRE, markeredgecolor="none", markersize=8, label="Pre-PC (green)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=GREEN_POST, markeredgecolor="none", markersize=8, label="Post-PC (green)"),
    ]
    red_handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=RED_PRE, markeredgecolor="none", markersize=8, label="Pre-PC (red)"),
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=RED_POST, markeredgecolor="none", markersize=8, label="Post-PC (red)"),
    ]
    axes[0].legend(handles=green_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.26), ncol=2, fontsize=REPORT_LEGEND_SIZE)
    axes[1].legend(handles=red_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.26), ncol=2, fontsize=REPORT_LEGEND_SIZE)
    fig.tight_layout(w_pad=3.4, rect=(0, 0, 1, 0.92))
    save(fig, figures_dir, "fig0_paired_raw_pre_post_intensities")


def make_red_vs_green(fov_df, linkers, figures_dir):
    fig, ax = plt.subplots(figsize=(6.6, 5.2), facecolor="white")
    ax.set_title("Red Increase vs Green Decrease", fontweight="bold")
    for linker in linkers:
        sub = fov_df[fov_df["linker"] == linker]
        ax.scatter(
            sub["green_decrease"],
            sub["red_increase_initial_norm"],
            s=75,
            color=LINKER_COLORS.get(linker, "#777777"),
            edgecolors="white",
            linewidths=0.8,
            label=linker,
            zorder=4,
        )
        for _, row in sub.iterrows():
            ax.text(row["green_decrease"], row["red_increase_initial_norm"], str(row["fov"]), fontsize=7, ha="left", va="bottom")
    ax.axhline(0, color="#aaaaaa", lw=0.9, ls="--")
    ax.axvline(0, color="#aaaaaa", lw=0.9, ls="--")
    ax.set_xlabel("Green decrease")
    ax.set_ylabel("Initial-normalized red increase")
    leg = ax.legend(title="Linker", frameon=False)
    leg.get_title().set_color("black")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, figures_dir, "fig2_red_increase_vs_green_decrease")


def make_fov_distributions(df, linkers, figures_dir):
    metrics = [
        ("green_decrease", "Green decrease"),
        ("red_increase_initial_norm", "Initial-normalized red increase"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="white")
    xs = np.arange(len(linkers))
    for ax, (col, title) in zip(axes, metrics):
        for i, linker in enumerate(linkers):
            vals = df.loc[df["linker"] == linker, col].dropna().to_numpy(dtype=float)
            box_with_points(ax, i, vals, LINKER_COLORS.get(linker, "#777777"))
        ax.set_xticks(xs)
        ax.set_xticklabels([LINKER_DISPLAY.get(linker, linker) for linker in linkers], rotation=0, ha="center")
        ax.set_title(title, fontweight="bold")
        ax.axhline(0, color="#aaaaaa", lw=0.8, ls="--")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
    fig.tight_layout()
    save(fig, figures_dir, "fig3_boxplot_fov_level_distributions")


def make_fov_qc_summary(fov_df, linkers, figures_dir):
    fig, ax = plt.subplots(figsize=(7.2, 4.5), facecolor="white")
    xs = np.arange(len(linkers))
    for i, linker in enumerate(linkers):
        vals = fov_df.loc[fov_df["linker"] == linker, "foreground_fraction"].to_numpy(dtype=float)
        bar_with_points(ax, i, vals, LINKER_COLORS.get(linker, "#777777"))
    finalise_axis(ax, xs, linkers, "Foreground fraction of FOV", "QC Foreground Coverage", zero_line=False)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    save(fig, figures_dir, "fig4_qc_foreground_fraction")


def make_fov_qc_boxplot(fov_df, linkers, figures_dir):
    fig, ax = plt.subplots(figsize=(7.2, 4.5), facecolor="white")
    xs = np.arange(len(linkers))
    for i, linker in enumerate(linkers):
        vals = fov_df.loc[fov_df["linker"] == linker, "foreground_fraction"].to_numpy(dtype=float)
        box_with_points(ax, i, vals, LINKER_COLORS.get(linker, "#777777"))
    finalise_axis(ax, xs, linkers, "Foreground fraction of FOV", "QC Foreground Coverage", zero_line=False)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    save(fig, figures_dir, "fig4_boxplot_qc_foreground_fraction")


def make_figures(df, fov_df, figures_dir):
    setup(figures_dir)
    linkers = sorted(fov_df["linker"].dropna().unique(), key=linker_sort_key)
    make_raw_intensity_boxplots(df, linkers, figures_dir)
    make_metric_boxplots(fov_df, linkers, figures_dir)
    make_metric_dotplots(fov_df, linkers, figures_dir)
    make_red_vs_green(fov_df, linkers, figures_dir)
    make_fov_distributions(df, linkers, figures_dir)
    make_fov_qc_boxplot(fov_df, linkers, figures_dir)


def main():
    parser = argparse.ArgumentParser(description="Regenerate PHOCl-Cas9 figures from saved results CSVs.")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Folder containing per-linker CSV files")
    parser.add_argument("--figures-dir", default=DEFAULT_FIGURES_DIR, help="Folder where figures will be written")
    args = parser.parse_args()

    results_dir = args.results_dir
    figures_dir = args.figures_dir
    csvs = [
        os.path.join(results_dir, name)
        for name in os.listdir(results_dir)
        if name.endswith(".csv") and name not in {"all_cells.csv", "fov_summary.csv"}
    ]
    if not csvs:
        raise FileNotFoundError("No per-linker CSVs found in results/")
    df = pd.concat([pd.read_csv(path) for path in csvs], ignore_index=True)
    for linker, fov in EXCLUDED_FOVS:
        df = df[~((df["linker"] == linker) & (df["fov"] == fov))]
    fov_df = (
        df.groupby(["linker", "fov"], as_index=False)
        .agg(
            green_decrease=("green_decrease", "mean"),
            red_increase_initial_norm=("red_increase_initial_norm", "mean"),
            red_fold_change=("red_fold_change", "mean"),
            post_red_fraction=("post_red_fraction", "mean"),
            n_foreground_px=("n_foreground_px", "first"),
            foreground_fraction=("foreground_fraction", "first"),
        )
        .sort_values(["linker", "fov"])
    )
    fov_df.to_csv(os.path.join(results_dir, "fov_summary.csv"), index=False)
    df.to_csv(os.path.join(results_dir, "all_cells.csv"), index=False)
    make_figures(df, fov_df, figures_dir)


if __name__ == "__main__":
    main()
