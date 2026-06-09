from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")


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
    FIGURES_DIR.mkdir(exist_ok=True)


def parse_condition(cond):
    intensity = int(str(cond).split("__", 1)[0])
    duration = int(str(cond).rsplit("_", 1)[-1].replace("min", ""))
    return intensity, duration


def load_fov_summary():
    summary_path = RESULTS_DIR / "fov_summary_initial_norm_metrics.csv"
    if summary_path.exists():
        df = pd.read_csv(summary_path)
    else:
        csvs = sorted([
            p for p in RESULTS_DIR.glob("*.csv")
            if p.name not in {
                "all_conditions.csv",
                "fov_summary_initial_norm_metrics.csv",
                "fov_summary_fold_change_metrics.csv",
            }
        ])
        cell_df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
        denom = (cell_df["pre_green"] + cell_df["pre_red"]).clip(lower=1e-9)
        cell_df["red_gain_initial_norm"] = (cell_df["post_red"] - cell_df["pre_red"]) / denom
        cell_df["green_loss"] = (cell_df["pre_green"] - cell_df["post_green"]) / cell_df["pre_green"].clip(lower=1e-9)
        cell_df["post_red_fraction"] = cell_df["post_red"] / (cell_df["post_red"] + cell_df["post_green"]).clip(lower=1e-9)
        df = (cell_df.groupby(["condition", "fov"], as_index=False)
              .agg(red_gain_initial_norm=("red_gain_initial_norm", "mean"),
                   green_loss=("green_loss", "mean"),
                   post_red_fraction=("post_red_fraction", "mean"),
                   n_cells=("cell_id", "count")))
        df.to_csv(summary_path, index=False)

    df[["intensity", "duration"]] = df["condition"].apply(lambda c: pd.Series(parse_condition(c)))
    return df


def plot_metric(ax, df, metric, title, ylabel, colors):
    for intensity in sorted(df["intensity"].unique()):
        sub_meta = df[df["intensity"] == intensity]
        xs, ys, sds = [], [], []
        for duration in sorted(sub_meta["duration"].unique()):
            vals = sub_meta.loc[sub_meta["duration"] == duration, metric].dropna()
            xs.append(duration)
            ys.append(vals.mean())
            sds.append(vals.std(ddof=1) if len(vals) > 1 else 0)
        xs = np.array(xs)
        ys = np.array(ys)
        sds = np.array(sds)
        color = colors[intensity]
        ax.plot(xs, ys, "-o", lw=2.2, ms=7, color=color,
                label=f"{intensity}% 488 nm", zorder=4)
        ax.fill_between(xs, ys - sds, ys + sds, color=color, alpha=0.14)
        ax.errorbar(xs, ys, yerr=sds, fmt="none", color=color,
                    lw=1.3, capsize=4, capthick=1.3, zorder=5)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("PC Duration (min)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(df["duration"].unique()))
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)


def main():
    setup_style()
    df = load_fov_summary()
    intensities = sorted(df["intensity"].unique())
    palette = plt.cm.plasma(np.linspace(0.12, 0.82, len(intensities)))
    colors = {intensity: palette[i] for i, intensity in enumerate(intensities)}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="white")
    fig.suptitle("Prime Conversion Metrics vs Duration by 488 nm Intensity",
                 fontweight="bold", y=1.03)

    plot_metric(
        axes[0], df, "red_gain_initial_norm",
        "Initial-Normalized Red Gain",
        "(R_post - R_pre) / (G_pre + R_pre)",
        colors,
    )
    plot_metric(
        axes[1], df, "green_loss",
        "Green Loss",
        "(G_pre - G_post) / G_pre",
        colors,
    )
    plot_metric(
        axes[2], df, "post_red_fraction",
        "Post-red Fraction",
        "R_post / (R_post + G_post)",
        colors,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Intensity", frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=len(labels))
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    for ext in ["png", "pdf"]:
        fig.savefig(FIGURES_DIR / f"fig_combined_line_metrics.{ext}",
                    facecolor="white", edgecolor="white", transparent=False)
    plt.close(fig)
    print("saved fig_combined_line_metrics")


if __name__ == "__main__":
    main()
