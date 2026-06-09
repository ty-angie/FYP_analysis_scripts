import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")

GREEN_PRE = "#88CCEE"
GREEN_POST = "#0077BB"
RED_PRE = "#EE9944"
RED_POST = "#994411"
LOSS_COLOR = "#0072B2"
GAIN_COLOR = "#E69F00"
FRACTION_COLOR = "#CC79A7"
DOT = "#1a1a1a"
PAIR_LINE = "#9a9a9a"


def parse_condition_label(cond):
    m_int = re.search(r"^(\d+)", str(cond))
    m_dur = re.search(r"(\d+)min", str(cond), re.I)
    return (
        int(m_int.group(1)) if m_int else 99,
        int(m_dur.group(1)) if m_dur else 99,
    )


def condition_sort_key(cond):
    intensity, duration = parse_condition_label(cond)
    return intensity, duration, str(cond)


def setup_style():
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 11,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.linestyle": "--",
        "grid.color": "#cfcfcf",
        "grid.alpha": 0.65,
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.labelcolor": "black",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    FIG_DIR.mkdir(exist_ok=True)


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"{name}.{ext}", facecolor="white", edgecolor="white", transparent=False)
    plt.close(fig)
    print(f"saved {name}")


def load_cell_data():
    csvs = sorted(
        p for p in RESULTS_DIR.glob("[234]__100_*min.csv")
        if p.name != "all_conditions.csv"
    )
    if not csvs:
        raise FileNotFoundError("No per-condition CSVs found in results/")
    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    if "excluded" in df.columns:
        df = df[~df["excluded"].fillna(False).astype(bool)].copy()

    denom = (df["pre_green"] + df["pre_red"]).clip(lower=1e-9)
    df["red_gain_initial_norm"] = (df["post_red"] - df["pre_red"]) / denom
    df["green_loss"] = (df["pre_green"] - df["post_green"]) / df["pre_green"].clip(lower=1e-9)
    df["post_red_fraction"] = df["post_red"] / (df["post_red"] + df["post_green"]).clip(lower=1e-9)
    return df


def make_fov_means(df):
    return (
        df.groupby(["condition", "fov"], as_index=False)
        .agg(
            pre_green=("pre_green", "mean"),
            post_green=("post_green", "mean"),
            pre_red=("pre_red", "mean"),
            post_red=("post_red", "mean"),
            green_loss=("green_loss", "mean"),
            red_gain_initial_norm=("red_gain_initial_norm", "mean"),
            post_red_fraction=("post_red_fraction", "mean"),
            n_cells=("cell_id", "count"),
        )
    )


def draw_mean_sd(ax, x, vals, color, alpha=1.0):
    vals = pd.Series(vals).dropna().to_numpy()
    if len(vals) == 0:
        return
    mean = vals.mean()
    sd = vals.std(ddof=1) if len(vals) > 1 else 0
    ax.errorbar(
        x,
        mean,
        yerr=sd,
        fmt="_",
        color=color,
        alpha=alpha,
        ms=18,
        mew=2.2,
        lw=1.4,
        capsize=5,
        capthick=1.4,
        zorder=6,
    )


def draw_mean_only(ax, x, vals, color):
    vals = pd.Series(vals).dropna().to_numpy()
    if len(vals) == 0:
        return
    ax.plot(
        x,
        vals.mean(),
        marker="_",
        color=color,
        alpha=1.0,
        markersize=18,
        markeredgewidth=2.4,
        linestyle="None",
        zorder=6,
    )


def make_raw_intensity_dotplot(fov_df, conditions):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor="white")
    fig.suptitle("Raw Channel Intensities - Pre vs Post Photoconversion", fontweight="bold", y=1.03)

    configs = [
        (axes[0], "pre_green", "post_green", GREEN_PRE, GREEN_POST, "Green channel", "Pre-PC green", "Post-PC green"),
        (axes[1], "pre_red", "post_red", RED_PRE, RED_POST, "Red channel", "Pre-PC red", "Post-PC red"),
    ]
    group_gap = 1.0
    offset = 0.18
    rng = np.random.default_rng(4)

    for ax, pre_col, post_col, pre_color, post_color, title, pre_label, post_label in configs:
        y_max = 0
        xticks, xlabels = [], []

        for i, cond in enumerate(conditions):
            sub = fov_df[fov_df["condition"] == cond].sort_values("fov")
            xc = i * group_gap
            x_pre = xc - offset
            x_post = xc + offset
            jitter = rng.uniform(-0.035, 0.035, len(sub))

            for j, (_, row) in enumerate(sub.iterrows()):
                ax.plot(
                    [x_pre + jitter[j], x_post + jitter[j]],
                    [row[pre_col], row[post_col]],
                    color=PAIR_LINE,
                    alpha=0.55,
                    lw=1.0,
                    zorder=2,
                )

            ax.scatter(
                np.full(len(sub), x_pre) + jitter,
                sub[pre_col],
                s=32,
                color=pre_color,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )
            ax.scatter(
                np.full(len(sub), x_post) + jitter,
                sub[post_col],
                s=32,
                color=post_color,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )
            draw_mean_only(ax, x_pre, sub[pre_col], pre_color)
            draw_mean_only(ax, x_post, sub[post_col], post_color)

            y_max = max(y_max, sub[[pre_col, post_col]].to_numpy().max())
            xticks.append(xc)
            xlabels.append(cond)

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Mean intensity (BG-subtracted a.u.)")
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, rotation=30, ha="right")
        ax.set_ylim(0, y_max * 1.18)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
        ax.set_axisbelow(True)
        handles = [
            mlines.Line2D([], [], color=pre_color, marker="o", linestyle="None", markersize=7, label=pre_label),
            mlines.Line2D([], [], color=post_color, marker="o", linestyle="None", markersize=7, label=post_label),
            mlines.Line2D([], [], color=PAIR_LINE, lw=1.2, label="paired FOV"),
        ]
        ax.legend(handles=handles, frameon=False, loc="upper left")

    plt.tight_layout()
    save(fig, "fig1_raw_intensities_dot_paired")


def make_initial_norm_metric_dotplot(fov_df, conditions):
    metrics = [
        ("green_loss", "Green Loss", "(G_pre - G_post) / G_pre", LOSS_COLOR),
        ("red_gain_initial_norm", "Initial-Normalized Red Gain", "(R_post - R_pre) / (G_pre + R_pre)", GAIN_COLOR),
        ("post_red_fraction", "Post-red Fraction", "R_post / (R_post + G_post)", FRACTION_COLOR),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="white")
    fig.suptitle("Prime Conversion Metrics - FOV Dot Plots", fontweight="bold", y=1.03)

    xs = np.arange(len(conditions))
    rng = np.random.default_rng(7)
    for ax, (col, title, ylabel, color) in zip(axes, metrics):
        y_max = 0
        for i, cond in enumerate(conditions):
            vals = fov_df.loc[fov_df["condition"] == cond, col].dropna().to_numpy()
            jitter = rng.uniform(-0.08, 0.08, len(vals))
            ax.scatter(
                np.full(len(vals), xs[i]) + jitter,
                vals,
                s=36,
                color=color,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
            draw_mean_sd(ax, xs[i], vals, color, alpha=0.55)
            if len(vals):
                y_max = max(y_max, np.nanmax(vals))

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs)
        ax.set_xticklabels(conditions, rotation=30, ha="right")
        ax.set_ylim(0, y_max * 1.22 if y_max > 0 else 1)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
        ax.set_axisbelow(True)

    plt.tight_layout()
    save(fig, "fig2_initial_norm_metrics_dot")


def main():
    setup_style()
    cell_df = load_cell_data()
    fov_df = make_fov_means(cell_df)
    conditions = sorted(fov_df["condition"].unique(), key=condition_sort_key)
    make_raw_intensity_dotplot(fov_df, conditions)
    make_initial_norm_metric_dotplot(fov_df, conditions)


if __name__ == "__main__":
    main()
