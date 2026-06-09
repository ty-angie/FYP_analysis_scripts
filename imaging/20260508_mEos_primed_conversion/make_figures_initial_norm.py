import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


FIG_DIR = Path("figures")
RESULTS_DIR = Path("results")

LOSS_COLOR = "#0072B2"       # Okabe-Ito blue
GAIN_COLOR = "#E69F00"       # Okabe-Ito orange
FRACTION_COLOR = "#CC79A7"   # Okabe-Ito reddish purple
DOT = "#1a1a1a"
PALETTE = ["#2c7bb6", "#d7191c", "#1a9641", "#fdae61", "#7b2d8b", "#f46d43", "#3288bd", "#abdda4", "#e6f598"]
MARKERS = ["o", "s", "^", "D", "v", "P", "*", "X", "h"]


def parse_condition_label(cond):
    m_int = re.search(r"^(\d+)", cond)
    m_dur = re.search(r"(\d+)min", cond, re.I)
    return (int(m_int.group(1)) if m_int else None,
            int(m_dur.group(1)) if m_dur else None)


def condition_sort_key(cond):
    intensity, duration = parse_condition_label(cond)
    return (intensity or 99, duration or 99, cond)


def load_data():
    csvs = sorted([p for p in RESULTS_DIR.glob("*.csv") if p.name != "all_conditions.csv"])
    if not csvs:
        raise FileNotFoundError("No per-condition CSVs found in results/")
    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    denom = (df["pre_green"] + df["pre_red"]).clip(lower=1e-9)
    df["red_gain_initial_norm"] = (df["post_red"] - df["pre_red"]) / denom
    df["green_loss"] = (df["pre_green"] - df["post_green"]) / df["pre_green"].clip(lower=1e-9)
    df["post_red_fraction"] = df["post_red"] / (df["post_red"] + df["post_green"]).clip(lower=1e-9)
    return df


def fov_means(df):
    return (df.groupby(["condition", "fov"], as_index=False)
              .agg(green_loss=("green_loss", "mean"),
                   red_gain_initial_norm=("red_gain_initial_norm", "mean"),
                   post_red_fraction=("post_red_fraction", "mean"),
                   n_cells=("cell_id", "count")))


def setup():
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


def bar_with_points(ax, x, vals, color, width=0.52):
    vals = pd.Series(vals).dropna().to_numpy()
    mean = vals.mean()
    sd = vals.std(ddof=1) if len(vals) > 1 else 0
    ax.bar(x, mean, width, color=color, alpha=0.82, edgecolor="white", linewidth=0.5, zorder=3)
    ax.errorbar(x, mean, yerr=sd, fmt="none", color="#333333", lw=1.3, capsize=4, capthick=1.3, zorder=4)
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-width * 0.28, width * 0.28, len(vals))
    ax.scatter(x + jitter, vals, s=22, color=DOT, edgecolors="none", zorder=5)
    return mean


def finalise_group_axis(ax, xs, labels, ylabel, title):
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)


def make_fig2(fov_df, conditions):
    metrics = [
        ("green_loss", "Green loss\n(G_pre - G_post) / G_pre", "Green loss", LOSS_COLOR),
        ("red_gain_initial_norm", "Initial-normalized red gain\n(R_post - R_pre) / (G_pre + R_pre)", "Red gain", GAIN_COLOR),
        ("post_red_fraction", "Post red fraction\nR_post / (R_post + G_post)", "Post red fraction", FRACTION_COLOR),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="white")
    fig.suptitle("Prime Conversion Metrics Using Initial-Normalized Red Gain", fontweight="bold", y=1.03)
    xs = np.arange(len(conditions))
    for ax, (col, ylabel, title, color) in zip(axes, metrics):
        for i, cond in enumerate(conditions):
            vals = fov_df.loc[fov_df["condition"] == cond, col]
            bar_with_points(ax, i, vals, color)
        finalise_group_axis(ax, xs, conditions, ylabel, title)
    plt.tight_layout()
    save(fig, "fig2_initial_norm_metrics")


def make_fig3(fov_df, conditions):
    colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(conditions)}
    fig, ax = plt.subplots(figsize=(8.4, 5.5), facecolor="white")
    fig.patch.set_facecolor("white")
    ax.set_title("Useful Red Gain vs Green Loss", fontweight="bold")
    for i, cond in enumerate(conditions):
        sub = fov_df[fov_df["condition"] == cond]
        ax.scatter(sub["green_loss"], sub["red_gain_initial_norm"],
                   color=colors[cond], marker=MARKERS[i % len(MARKERS)],
                   s=65, edgecolors="white", linewidths=0.8, label=cond, zorder=4)
    ax.axhline(0, color="#aaaaaa", lw=0.9, ls="--")
    ax.axvline(0, color="#aaaaaa", lw=0.9, ls="--")
    ax.set_xlabel("Green loss: (G_pre - G_post) / G_pre")
    ax.set_ylabel("Initial-normalized red gain")
    leg = ax.legend(title="Condition", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    leg.get_title().set_color("black")
    ax.set_axisbelow(True)
    plt.tight_layout()
    save(fig, "fig3_initial_norm_red_gain_vs_green_loss")


def make_fig4(fov_df, conditions):
    meta = pd.DataFrame([(c, *parse_condition_label(c)) for c in conditions],
                        columns=["condition", "intensity", "duration"]).dropna()
    intensities = sorted(meta["intensity"].unique())
    int_colors = plt.cm.plasma(np.linspace(0.15, 0.8, len(intensities)))
    fig, ax = plt.subplots(figsize=(6.8, 5), facecolor="white")
    ax.set_title("Initial-Normalized Red Gain vs Duration", fontweight="bold")
    for i, intensity in enumerate(intensities):
        rows = meta[meta["intensity"] == intensity].sort_values("duration")
        xs, ys, errs = [], [], []
        for _, row in rows.iterrows():
            vals = fov_df.loc[fov_df["condition"] == row["condition"], "red_gain_initial_norm"].dropna()
            xs.append(row["duration"])
            ys.append(vals.mean())
            errs.append(vals.std(ddof=1) if len(vals) > 1 else 0)
        xs, ys, errs = np.array(xs), np.array(ys), np.array(errs)
        ax.plot(xs, ys, "-o", lw=2.2, ms=7, color=int_colors[i], label=f"{intensity}% 488 nm", zorder=4)
        ax.fill_between(xs, ys - errs, ys + errs, color=int_colors[i], alpha=0.15)
        ax.errorbar(xs, ys, yerr=errs, fmt="none", color=int_colors[i], lw=1.3, capsize=4, capthick=1.3)
    ax.set_xlabel("PC Duration (min)")
    ax.set_ylabel("Initial-normalized red gain")
    ax.set_xticks(sorted(meta["duration"].unique()))
    leg = ax.legend(title="Intensity", frameon=False)
    leg.get_title().set_color("black")
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    save(fig, "fig4_initial_norm_red_gain_lines")


def make_fig5(fov_df, conditions):
    meta = pd.DataFrame([(c, *parse_condition_label(c)) for c in conditions],
                        columns=["condition", "intensity", "duration"]).dropna()
    configs = [
        ("red_gain_initial_norm", "Initial-Normalized Red Gain", "Red gain", "OrRd", 3),
        ("green_loss", "Green Loss", "Green loss", "Greens", 2),
        ("post_red_fraction", "Post Red Fraction", "Post red fraction", "Purples", 2),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor="white")
    fig.suptitle("Prime Conversion Metrics - Intensity x Duration (mean +/- SD)", fontweight="bold", y=1.04)
    for ax, (metric, title, cbar_label, cmap, decimals) in zip(axes, configs):
        meta[f"{metric}_mean"] = meta["condition"].map(lambda c: fov_df.loc[fov_df["condition"] == c, metric].mean())
        meta[f"{metric}_sd"] = meta["condition"].map(lambda c: fov_df.loc[fov_df["condition"] == c, metric].std(ddof=1))
        hm = meta.pivot(index="intensity", columns="duration", values=f"{metric}_mean").sort_index(ascending=False)
        sd = meta.pivot(index="intensity", columns="duration", values=f"{metric}_sd").reindex(hm.index)
        vmax = np.nanmax(hm.values) * 1.15
        im = ax.imshow(hm.values, cmap=cmap, aspect="auto", vmin=0, vmax=vmax if np.isfinite(vmax) and vmax > 0 else 1)
        ax.set_xticks(range(len(hm.columns)))
        ax.set_xticklabels([f"{int(d)} min" for d in hm.columns])
        ax.set_yticks(range(len(hm.index)))
        ax.set_yticklabels([f"{int(i)}%" for i in hm.index])
        ax.set_xlabel("PC Duration")
        ax.set_ylabel("488 nm Intensity" if ax is axes[0] else "")
        ax.set_title(title, fontweight="bold")
        ax.grid(False)
        for r in range(hm.shape[0]):
            for c in range(hm.shape[1]):
                val, err = hm.values[r, c], sd.values[r, c]
                if np.isfinite(val):
                    text = f"{val:.{decimals}f}\n+/-{err:.{decimals}f}" if np.isfinite(err) else f"{val:.{decimals}f}"
                    ax.text(c, r, text, ha="center", va="center", fontsize=8.5, fontweight="bold", color="black")
        cb = plt.colorbar(im, ax=ax, label=cbar_label, shrink=0.78, pad=0.02)
        cb.ax.yaxis.label.set_color("black")
        cb.ax.tick_params(colors="black")
    plt.tight_layout()
    save(fig, "fig5_initial_norm_heatmaps")


def main():
    setup()
    df = load_data()
    fov_df = fov_means(df)
    conditions = sorted(fov_df["condition"].unique(), key=condition_sort_key)
    fov_df.to_csv(RESULTS_DIR / "fov_summary_initial_norm_metrics.csv", index=False)
    make_fig2(fov_df, conditions)
    make_fig3(fov_df, conditions)
    make_fig4(fov_df, conditions)
    make_fig5(fov_df, conditions)
    print("New initial-normalized metric figures saved in figures/")


if __name__ == "__main__":
    main()
