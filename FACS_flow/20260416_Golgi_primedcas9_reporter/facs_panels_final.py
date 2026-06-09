"""
FACS figure generator for WT / TM / RER samples.

This script creates individual publication-ready FACS panels from an input
directory containing .fcs files. It is designed for papers or PowerPoint figures
where each panel should be arranged manually.

Generated outputs:
  panelA_scatter.pdf/.png
  panelB_singlets.pdf/.png
  panelC_tdtomato_gate.pdf/.png
  panelD_mirfp703_gate.pdf/.png
  panelE_mirfp703_overlay.pdf/.png
  panelF_tdtomato_overlay.pdf/.png
  panelG_leakage.pdf/.png
  panelH_mirfp_positive_bar.pdf/.png
  panelI_sort_leakage_bar.pdf/.png
  figure_gating_flow.pdf/.png
  gating_summary.csv

Typical use:
  python facs_panels_final.py --input-dir 260416_AT_100um_HLA --output-dir facs_output

Dependencies:
  pip install flowio numpy pandas matplotlib scipy
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter


SAMPLES = ("WT", "TM", "RER")
SINGLE_PANEL_SIZE = (4.2, 2.8)
HIST_PANEL_SIZE = (4.8, 3.4)
BAR_PANEL_SIZE = (3.8, 3.2)

DEFAULT_SAMPLE_LABELS = {
    "WT": "WT (HeLa)",
    "TM": "TM",
    "RER": "RER",
}

DEFAULT_SAMPLE_COLORS = {
    "WT": "#888888",
    "TM": "#1565C0",
    "RER": "#2E7D32",
}

GATE_COL = "#222222"

# FCS channel names used by the Aria export. Override with CLI flags if your
# future exports use different names.
DEFAULT_FSC_A = "FSC-A"
DEFAULT_FSC_H = "FSC-H"
DEFAULT_SSC_A = "SSC-A"
DEFAULT_TDOM = "PE-Texas Red-A/tdTomato"
DEFAULT_MIRFP = "APC-Alexa 700-A/miRFP700"

# Polygon gates in raw instrument units, digitised from the FACSDiva PDF.
# The lower-left corner is deliberately tightened to exclude debris/dead-cell
# events with very low FSC-A/SSC-A.
CELLS_X = np.array([62, 62, 105, 225, 225, 160, 62]) * 1e3
CELLS_Y = np.array([18, 75, 150, 138, 42, 5, 18]) * 1e3
SING_X = np.array([25, 55, 220, 160, 42]) * 1e3
SING_Y = np.array([55, 42, 180, 222, 85]) * 1e3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate individual FACS gating and histogram figures."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing WT, TM, and RER .fcs files.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where PNG/PDF figures and CSV summary will be written.",
    )
    parser.add_argument(
        "--wt",
        type=Path,
        help="Optional explicit WT .fcs file. Relative paths are resolved from input-dir.",
    )
    parser.add_argument(
        "--tm",
        type=Path,
        help="Optional explicit TM .fcs file. Relative paths are resolved from input-dir.",
    )
    parser.add_argument(
        "--rer",
        type=Path,
        help="Optional explicit RER .fcs file. Relative paths are resolved from input-dir.",
    )
    parser.add_argument(
        "--representative",
        choices=SAMPLES,
        default="TM",
        help="Sample used for gating strategy panels A-D. Default: TM.",
    )
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=99.5,
        help="WT percentile used to set tdTomato and miRFP703 thresholds. Default: 99.5.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["pdf", "png"],
        choices=["pdf", "png", "svg"],
        help="Figure formats to save. Default: pdf png.",
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        default=["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
        choices=["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
        help="Figure panels to generate. Default: A B C D E F G H I J.",
    )
    parser.add_argument("--fsc-a", default=DEFAULT_FSC_A, help="FSC-A channel name.")
    parser.add_argument("--fsc-h", default=DEFAULT_FSC_H, help="FSC-H channel name.")
    parser.add_argument("--ssc-a", default=DEFAULT_SSC_A, help="SSC-A channel name.")
    parser.add_argument("--tdom", default=DEFAULT_TDOM, help="tdTomato channel name.")
    parser.add_argument("--mirfp", default=DEFAULT_MIRFP, help="miRFP703 channel name.")
    parser.add_argument("--font", default="Arial", help="Matplotlib font family.")
    parser.add_argument(
        "--histogram-style",
        choices=["stacked", "overlap"],
        default="stacked",
        help="Style for panels E/F. Default: stacked.",
    )
    return parser.parse_args()


def configure_style(font: str) -> None:
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def resolve_sample_paths(args: argparse.Namespace) -> dict[str, Path]:
    input_dir = args.input_dir.resolve()
    explicit = {"WT": args.wt, "TM": args.tm, "RER": args.rer}
    paths: dict[str, Path] = {}

    for sample, user_path in explicit.items():
        if user_path is None:
            continue
        candidate = user_path if user_path.is_absolute() else input_dir / user_path
        paths[sample] = candidate.resolve()

    fcs_files = sorted({path.resolve() for path in input_dir.glob("*") if path.suffix.lower() == ".fcs"})
    for sample in SAMPLES:
        if sample in paths:
            continue
        matches = [
            path
            for path in fcs_files
            if re.search(rf"(^|[^A-Za-z0-9]){sample}([^A-Za-z0-9]|$)", path.stem)
        ]
        if len(matches) == 1:
            paths[sample] = matches[0].resolve()
        elif len(matches) > 1:
            names = ", ".join(path.name for path in matches)
            raise ValueError(
                f"Found multiple {sample} files: {names}. Use --{sample.lower()} to choose one."
            )
        else:
            raise FileNotFoundError(
                f"No {sample} .fcs file found in {input_dir}. "
                f"Use --{sample.lower()} to provide it explicitly."
            )

    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing FCS file(s): " + ", ".join(missing))
    return paths


def load_fcs(path: Path) -> pd.DataFrame:
    try:
        import flowio
    except ImportError as exc:
        raise ImportError("Missing dependency: install with `pip install flowio`.") from exc

    fcs = flowio.FlowData(str(path))
    data = np.reshape(fcs.events, (-1, fcs.channel_count))
    cols = [
        fcs.channels[i]["pnn"]
        + (f"/{fcs.channels[i]['pns']}" if fcs.channels[i]["pns"] else "")
        for i in range(1, fcs.channel_count + 1)
    ]
    return pd.DataFrame(data, columns=cols)


def require_channels(raw: dict[str, pd.DataFrame], channels: dict[str, str]) -> None:
    available = set().union(*(set(df.columns) for df in raw.values()))
    missing = [value for value in channels.values() if value not in available]
    if not missing:
        return
    preview = "\n  ".join(sorted(available))
    raise ValueError(
        "These channel names were not found: "
        + ", ".join(missing)
        + "\n\nAvailable channels:\n  "
        + preview
    )


def poly_mask(df: pd.DataFrame, xv: np.ndarray, yv: np.ndarray, xc: str, yc: str) -> pd.DataFrame:
    pts = np.column_stack([df[xc].values, df[yc].values])
    return df[MPath(np.column_stack([xv, yv])).contains_points(pts)]


def get_cells_and_singlets(
    df: pd.DataFrame, fsc_a: str, fsc_h: str, ssc_a: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = poly_mask(df, CELLS_X, CELLS_Y, fsc_a, ssc_a)
    singlets = poly_mask(cells, SING_X, SING_Y, fsc_a, fsc_h)
    return cells, singlets


def gate_samples(
    raw: dict[str, pd.DataFrame],
    channels: dict[str, str],
    threshold_percentile: float,
) -> tuple[dict[str, dict[str, pd.DataFrame]], float, float]:
    _, wt_singlets = get_cells_and_singlets(
        raw["WT"], channels["fsc_a"], channels["fsc_h"], channels["ssc_a"]
    )
    if wt_singlets.empty:
        raise ValueError("WT singlet gate is empty. Check gate coordinates or channel names.")

    tdom_thresh = np.percentile(wt_singlets[channels["tdom"]].values, threshold_percentile)
    mirfp_thresh = np.percentile(wt_singlets[channels["mirfp"]].values, threshold_percentile)

    gated = {}
    for sample, df in raw.items():
        cells, singlets = get_cells_and_singlets(
            df, channels["fsc_a"], channels["fsc_h"], channels["ssc_a"]
        )
        tomato_neg = singlets[singlets[channels["tdom"]] < tdom_thresh]
        mirfp_pos = singlets[singlets[channels["mirfp"]] >= mirfp_thresh]
        gated[sample] = {
            "all": df,
            "cells": cells,
            "singlets": singlets,
            "tomato_neg": tomato_neg,
            "mirfp_pos": mirfp_pos,
            "sort": mirfp_pos[mirfp_pos[channels["tdom"]] < tdom_thresh],
            "leak": mirfp_pos[mirfp_pos[channels["tdom"]] >= tdom_thresh],
        }

    return gated, float(tdom_thresh), float(mirfp_thresh)


def save_summary(
    output_dir: Path,
    gated: dict[str, dict[str, pd.DataFrame]],
    tdom_thresh: float,
    mirfp_thresh: float,
) -> None:
    rows = []
    for sample in SAMPLES:
        g = gated[sample]
        n_all = len(g["all"])
        n_cells = len(g["cells"])
        n_singlets = len(g["singlets"])
        n_tomato = len(g["tomato_neg"])
        n_mirfp = len(g["mirfp_pos"])
        n_sort = len(g["sort"])
        n_leak = len(g["leak"])
        rows.append(
            {
                "Sample": sample,
                "All events": n_all,
                "Cells (gate A)": n_cells,
                "Cells % of all": pct(n_cells, n_all),
                "Singlets (gate B)": n_singlets,
                "Singlets % of cells": pct(n_singlets, n_cells),
                "tdTomato- (gate C)": n_tomato,
                "tdTomato- % of singlets": pct(n_tomato, n_singlets),
                "miRFP703+ (gate D)": n_mirfp,
                "miRFP703+ % of singlets": pct(n_mirfp, n_singlets),
                "Sort target (miRFP703+/tdTomato-)": n_sort,
                "Sort target % of miRFP703+": pct(n_sort, n_mirfp),
                "Leakage (miRFP703+/tdTomato+)": n_leak,
                "Leakage % of miRFP703+": pct(n_leak, n_mirfp),
                "tdTomato threshold": round(tdom_thresh, 2),
                "miRFP703 threshold": round(mirfp_thresh, 2),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "gating_summary.csv", index=False)


def pct(numerator: int, denominator: int) -> float:
    return round(100 * numerator / denominator, 1) if denominator else 0.0


def density_scatter(ax: plt.Axes, x: pd.Series, y: pd.Series, bins: int = 100) -> None:
    x_arr = np.asarray(x, float)
    y_arr = np.asarray(y, float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    hist, x_edges, y_edges = np.histogram2d(x_arr, y_arr, bins=bins)
    hist = gaussian_filter(hist.astype(float), sigma=1.5)
    x_idx = np.clip(np.searchsorted(x_edges, x_arr) - 1, 0, hist.shape[0] - 1)
    y_idx = np.clip(np.searchsorted(y_edges, y_arr) - 1, 0, hist.shape[1] - 1)
    density = hist[x_idx, y_idx]
    order = density.argsort()
    ax.scatter(
        x_arr[order],
        y_arr[order],
        c=density[order],
        s=3,
        cmap="viridis",
        linewidths=0,
        rasterized=True,
        alpha=0.85,
    )


def pct_box(ax: plt.Axes, value: float) -> None:
    ax.text(
        0.97,
        0.96,
        f"{value:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color=GATE_COL,
        bbox=dict(
            facecolor="white",
            edgecolor=GATE_COL,
            boxstyle="round,pad=0.3",
            alpha=0.95,
            lw=0.8,
        ),
    )


def log_fmt(value: float, _position: int | None = None) -> str:
    if value <= 0:
        return "0"
    exponent = int(round(np.log10(value)))
    return f"$10^{{{exponent}}}$"


def symlog_histogram(
    values: np.ndarray,
    x_min: float = -1000,
    x_max: float = 3e5,
    bins: int = 120,
    linthresh: float = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram fluorescence values without clipping negative values to 1."""

    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    values = np.clip(values, x_min, x_max)

    def transform(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log10(1 + np.abs(x) / linthresh)

    def inverse(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * linthresh * (np.power(10, np.abs(x)) - 1)

    edges_t = np.linspace(transform(np.array([x_min]))[0], transform(np.array([x_max]))[0], bins + 1)
    counts, _ = np.histogram(transform(values), bins=edges_t)
    if counts.max() > 0:
        counts = counts / counts.max()
    centers = inverse((edges_t[:-1] + edges_t[1:]) / 2)
    return centers, counts


def log10_histogram(
    values: np.ndarray,
    x_min: float = -0.2,
    x_max: float = 5.0,
    bins: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    transformed = np.log10(np.clip(values, 1, None))
    transformed = np.clip(transformed, x_min, x_max)
    counts, edges = np.histogram(transformed, bins=np.linspace(x_min, x_max, bins + 1))
    if counts.max() > 0:
        counts = counts / counts.max()
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, counts


def configure_fluorescence_axis(ax: plt.Axes, x_min: float = -1000, x_max: float = 3e5) -> None:
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(x_min, x_max)
    ax.xaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000, 100000]))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, pos: "0" if value == 0 else log_fmt(abs(value), pos))
    )


def plot_stacked_histograms(
    ax: plt.Axes,
    context: PlotContext,
    channel: str,
    threshold: float,
    xlabel: str,
    threshold_label: str,
) -> None:
    offsets = np.arange(len(SAMPLES) - 1, -1, -1, dtype=float)
    height = 0.82
    handles = []

    for offset, sample in zip(offsets, SAMPLES):
        values = context.gated[sample]["singlets"][channel].values
        centers, counts = symlog_histogram(values)
        y = offset + counts * height
        ax.fill_between(
            centers,
            offset,
            y,
            color=context.sample_colors[sample],
            alpha=0.28,
            linewidth=0,
        )
        ax.plot(centers, y, color=context.sample_colors[sample], lw=1.8)
        ax.axhline(offset, color=context.sample_colors[sample], lw=0.9, alpha=0.75)
        handles.append(
            plt.Line2D(
                [0],
                [0],
                color=context.sample_colors[sample],
                lw=2,
                label=context.sample_labels[sample],
            )
        )

    ax.axvline(threshold, color=GATE_COL, lw=1.2, ls="--", zorder=6)
    handles.append(plt.Line2D([0], [0], color=GATE_COL, lw=1.2, ls="--", label=threshold_label))
    configure_fluorescence_axis(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalised count (offset)")
    ax.set_yticks(offsets)
    ax.set_yticklabels([])
    ax.set_ylim(-0.05, offsets[0] + height + 0.18)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    style_panel_axis(ax, grid=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=7,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
        handlelength=1.4,
        handletextpad=0.5,
    )


def plot_overlap_histograms(
    ax: plt.Axes,
    context: PlotContext,
    channel: str,
    threshold: float,
    xlabel: str,
    threshold_label: str,
) -> None:
    for sample in SAMPLES:
        values = context.gated[sample]["singlets"][channel].values
        centers, counts = symlog_histogram(values)
        ax.fill_between(centers, counts, alpha=0.2, color=context.sample_colors[sample])
        ax.plot(
            centers,
            counts,
            color=context.sample_colors[sample],
            lw=1.8,
            label=context.sample_labels[sample],
        )
    ax.axvline(threshold, color=GATE_COL, lw=1.2, ls="--", zorder=6, label=threshold_label)
    configure_fluorescence_axis(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalised count")
    ax.set_ylim(0, 1.08)
    style_panel_axis(ax, grid=False)
    ax.legend(
        frameon=False,
        fontsize=7,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0,
        handlelength=1.4,
        handletextpad=0.5,
    )


def save_figure(fig: plt.Figure, output_dir: Path, name: str, formats: list[str]) -> None:
    for fmt in formats:
        fig.savefig(output_dir / f"{name}.{fmt}")
    plt.close(fig)
    print(f"  saved {name}: " + ", ".join(f".{fmt}" for fmt in formats))


def style_panel_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.8, labelsize=8)
    if grid:
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35, color="#BDBDBD")
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)


def plot_panel_a(context: PlotContext) -> None:
    rep = context.representative
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.15, bottom=0.18, right=0.97, top=0.86)
    ax.set_title(f"{rep} cells gate", fontsize=10, fontweight="bold")
    density_scatter(ax, context.raw[rep][context.fsc_a] / 1e3, context.raw[rep][context.ssc_a] / 1e3)
    ax.plot(
        np.append(CELLS_X, CELLS_X[0]) / 1e3,
        np.append(CELLS_Y, CELLS_Y[0]) / 1e3,
        color=GATE_COL,
        lw=1.5,
        zorder=6,
    )
    pct_box(ax, pct(len(context.gated[rep]["cells"]), len(context.raw[rep])))
    ax.set_xlabel("FSC-A (x1000)")
    ax.set_ylabel("SSC-A (x1000)")
    ax.set_xlim(-5, 285)
    ax.set_ylim(-5, 285)
    style_panel_axis(ax, grid=False)
    save_figure(fig, context.output_dir, "panelA_scatter", context.formats)


def plot_panel_b(context: PlotContext) -> None:
    rep = context.representative
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.17, bottom=0.14, right=0.97, top=0.97)
    density_scatter(
        ax,
        context.gated[rep]["cells"][context.fsc_a] / 1e3,
        context.gated[rep]["cells"][context.fsc_h] / 1e3,
    )
    ax.plot(
        np.append(SING_X, SING_X[0]) / 1e3,
        np.append(SING_Y, SING_Y[0]) / 1e3,
        color=GATE_COL,
        lw=1.5,
        zorder=6,
    )
    pct_box(ax, pct(len(context.gated[rep]["singlets"]), len(context.gated[rep]["cells"])))
    ax.set_xlabel("FSC-A (x10$^3$)")
    ax.set_ylabel("FSC-H (x10$^3$)")
    ax.set_xlim(-5, 285)
    ax.set_ylim(-5, 230)
    style_panel_axis(ax, grid=False)
    save_figure(fig, context.output_dir, "panelB_singlets", context.formats)


def plot_panel_c(context: PlotContext) -> None:
    rep = context.representative
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.20, bottom=0.14, right=0.97, top=0.97)
    df_s = context.gated[rep]["singlets"]
    colors = [
        context.sample_colors[rep] if value >= context.tdom_thresh else "#888888"
        for value in df_s[context.tdom].values
    ]
    ax.scatter(
        df_s[context.fsc_a].values / 1e3,
        df_s[context.tdom].values,
        c=colors,
        s=2.5,
        alpha=0.4,
        linewidths=0,
        rasterized=True,
    )
    ax.axhline(context.tdom_thresh, color=GATE_COL, lw=1.5, zorder=6)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(-600, 3e5)
    ax.yaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000, 100000]))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, pos: "0" if value == 0 else log_fmt(abs(value), pos))
    )
    ax.text(
        15,
        context.tdom_thresh * 0.28,
        "tdTomato-",
        color=GATE_COL,
        fontsize=8,
        fontweight="bold",
        zorder=7,
    )
    pct_box(ax, pct(len(context.gated[rep]["tomato_neg"]), len(df_s)))
    ax.set_xlabel("FSC-A (x10$^3$)")
    ax.set_ylabel("tdTomato")
    ax.set_xlim(-5, 285)
    style_panel_axis(ax, grid=False)
    save_figure(fig, context.output_dir, "panelC_tdtomato_gate", context.formats)


def plot_panel_d(context: PlotContext) -> None:
    rep = context.representative
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.18, bottom=0.14, right=0.97, top=0.97)
    df_s = context.gated[rep]["singlets"]
    colors = [
        context.sample_colors[rep] if value >= context.mirfp_thresh else "#888888"
        for value in df_s[context.mirfp].values
    ]
    ax.scatter(
        np.clip(df_s[context.mirfp].values, 1, None),
        df_s[context.ssc_a].values / 1e3,
        c=colors,
        s=2.5,
        alpha=0.4,
        linewidths=0,
        rasterized=True,
    )
    ax.axvline(context.mirfp_thresh, color=GATE_COL, lw=1.5, zorder=6)
    ax.set_xscale("log")
    ax.set_xlim(10, 3e5)
    ax.set_ylim(-5, 285)
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=5))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(log_fmt))
    ax.text(
        context.mirfp_thresh * 1.4,
        255,
        "miRFP703+",
        color=GATE_COL,
        fontsize=8,
        fontweight="bold",
        zorder=7,
    )
    pct_box(ax, pct(len(context.gated[rep]["mirfp_pos"]), len(df_s)))
    ax.set_xlabel("miRFP703")
    ax.set_ylabel("SSC-A (x10$^3$)")
    style_panel_axis(ax, grid=False)
    save_figure(fig, context.output_dir, "panelD_mirfp703_gate", context.formats)


def plot_panel_e(context: PlotContext) -> None:
    fig, ax = plt.subplots(figsize=HIST_PANEL_SIZE)
    fig.subplots_adjust(left=0.16, bottom=0.15, right=0.74, top=0.97)
    if context.histogram_style == "overlap":
        plot_overlap_histograms(
            ax,
            context,
            context.mirfp,
            context.mirfp_thresh,
            "miRFP703",
            "miRFP703+ gate",
        )
    else:
        plot_stacked_histograms(
            ax,
            context,
            context.mirfp,
            context.mirfp_thresh,
            "miRFP703",
            "miRFP703+ gate",
        )
    save_figure(fig, context.output_dir, "panelE_mirfp703_overlay", context.formats)


def plot_panel_f(context: PlotContext) -> None:
    fig, ax = plt.subplots(figsize=HIST_PANEL_SIZE)
    fig.subplots_adjust(left=0.16, bottom=0.15, right=0.74, top=0.97)
    if context.histogram_style == "overlap":
        plot_overlap_histograms(
            ax,
            context,
            context.tdom,
            context.tdom_thresh,
            "tdTomato",
            "tdTomato- gate",
        )
    else:
        plot_stacked_histograms(
            ax,
            context,
            context.tdom,
            context.tdom_thresh,
            "tdTomato",
            "tdTomato- gate",
        )
    save_figure(fig, context.output_dir, "panelF_tdtomato_overlay", context.formats)


def plot_panel_g(context: PlotContext) -> None:
    fig, ax = plt.subplots(figsize=BAR_PANEL_SIZE)
    fig.subplots_adjust(left=0.18, bottom=0.16, right=0.97, top=0.97)
    sort_pcts = []
    leak_pcts = []
    n_mirfp = []
    for sample in SAMPLES:
        n_positive = len(context.gated[sample]["mirfp_pos"])
        sort_pcts.append(pct(len(context.gated[sample]["sort"]), n_positive))
        leak_pcts.append(pct(len(context.gated[sample]["leak"]), n_positive))
        n_mirfp.append(n_positive)

    x = np.arange(len(SAMPLES))
    width = 0.38
    colors = [context.sample_colors[sample] for sample in SAMPLES]
    bars_sort = ax.bar(
        x - width / 2,
        sort_pcts,
        width,
        color=colors,
        alpha=0.85,
        edgecolor="none",
        label="Sort target (miRFP703+/tdTomato-)",
    )
    bars_leak = ax.bar(
        x + width / 2,
        leak_pcts,
        width,
        color=colors,
        alpha=0.4,
        edgecolor=colors,
        linewidth=1.0,
        hatch="///",
        label="Leakage (miRFP703+/tdTomato+)",
    )

    for bar, value in list(zip(bars_sort, sort_pcts)) + list(zip(bars_leak, leak_pcts)):
        if value > 2:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
            fontsize=7,
                color="#333333",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([context.sample_labels[sample] for sample in SAMPLES])
    ax.set_ylabel("% of miRFP703+ cells")
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=1.2, handletextpad=0.4)
    style_panel_axis(ax)
    for i, n_positive in enumerate(n_mirfp):
        ax.text(
            i,
            -13,
            f"n={n_positive}",
            ha="center",
            fontsize=7,
            color="#666666",
            transform=ax.get_xaxis_transform(),
        )
    save_figure(fig, context.output_dir, "panelG_leakage", context.formats)


def style_summary_bar_axis(ax: plt.Axes) -> None:
    style_panel_axis(ax)


def add_bar_labels(ax: plt.Axes, bars, suffix: str = "%") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.8,
            f"{height:.1f}{suffix}",
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
            color="#333333",
        )


def plot_panel_h(context: PlotContext) -> None:
    samples = ["TM", "RER"]
    values = [
        pct(len(context.gated[sample]["mirfp_pos"]), len(context.gated[sample]["singlets"]))
        for sample in samples
    ]

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    fig.subplots_adjust(left=0.18, bottom=0.20, right=0.97, top=0.84)
    x = np.arange(len(samples))
    bars = ax.bar(
        x,
        values,
        width=0.52,
        color=[context.sample_colors[sample] for sample in samples],
        alpha=0.82,
        edgecolor="none",
    )
    add_bar_labels(ax, bars)
    ax.set_title("miRFP703+ singlets", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([context.sample_labels[sample] for sample in samples])
    ax.set_ylabel("% of singlets")
    ax.set_ylim(0, max(values) * 1.35 if values else 10)
    style_summary_bar_axis(ax)
    save_figure(fig, context.output_dir, "panelH_mirfp_positive_bar", context.formats)


def plot_panel_i(context: PlotContext) -> None:
    samples = ["TM", "RER"]
    sort_values = []
    leak_values = []
    for sample in samples:
        n_positive = len(context.gated[sample]["mirfp_pos"])
        sort_values.append(pct(len(context.gated[sample]["sort"]), n_positive))
        leak_values.append(pct(len(context.gated[sample]["leak"]), n_positive))

    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    fig.subplots_adjust(left=0.15, bottom=0.18, right=0.97, top=0.70)
    fig.suptitle("Sort population and leakage", fontsize=10, fontweight="bold", y=0.98)
    x = np.arange(len(samples))
    width = 0.34
    sort_bars = ax.bar(
        x - width / 2,
        sort_values,
        width,
        color="#7FB5E6",
        edgecolor="none",
        label="tdTomato- sort target",
    )
    leak_bars = ax.bar(
        x + width / 2,
        leak_values,
        width,
        color="#1F6FBD",
        edgecolor="none",
        label="tdTomato+ leakage",
    )
    add_bar_labels(ax, sort_bars)
    add_bar_labels(ax, leak_bars)
    ax.set_xticks(x)
    ax.set_xticklabels([context.sample_labels[sample] for sample in samples])
    ax.set_ylabel("% of miRFP703+ cells")
    ax.set_ylim(0, 105)
    fig.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=2,
        handlelength=1.2,
        handletextpad=0.5,
    )
    style_summary_bar_axis(ax)
    save_figure(fig, context.output_dir, "panelI_sort_leakage_bar", context.formats)


def density_scatter_colored(
    ax: plt.Axes,
    x: pd.Series,
    y: pd.Series,
    bins: int = 100,
    s: float = 1.2,
    cmap: str = "turbo",
) -> None:
    x_arr = np.asarray(x, float)
    y_arr = np.asarray(y, float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    hist, x_edges, y_edges = np.histogram2d(x_arr, y_arr, bins=bins)
    hist = gaussian_filter(hist.astype(float), sigma=1.3)
    x_idx = np.clip(np.searchsorted(x_edges, x_arr) - 1, 0, hist.shape[0] - 1)
    y_idx = np.clip(np.searchsorted(y_edges, y_arr) - 1, 0, hist.shape[1] - 1)
    density = hist[x_idx, y_idx]
    order = density.argsort()
    ax.scatter(
        x_arr[order],
        y_arr[order],
        c=density[order],
        s=s,
        cmap=cmap,
        linewidths=0,
        rasterized=True,
        alpha=0.88,
    )


def small_gate_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.98,
        0.98,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        color="white",
        bbox=dict(facecolor="#333333", edgecolor="#333333", boxstyle="round,pad=0.22", lw=0.5),
    )


def configure_small_axes(ax: plt.Axes) -> None:
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.8, length=2.5, labelsize=6.5)


def plot_fluorescence_gate(ax: plt.Axes, context: PlotContext, sample: str) -> None:
    df_s = context.gated[sample]["singlets"]
    sort_mask = (df_s[context.tdom] < context.tdom_thresh) & (df_s[context.mirfp] >= context.mirfp_thresh)
    ax.scatter(
        df_s[context.tdom],
        df_s[context.mirfp],
        s=1.0,
        c="#777777",
        alpha=0.32,
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(
        df_s.loc[sort_mask, context.tdom],
        df_s.loc[sort_mask, context.mirfp],
        s=4.0,
        c=context.sample_colors[sample],
        alpha=0.90,
        linewidths=0,
        rasterized=True,
        zorder=5,
    )
    xmin, xmax = -1000, 2e4
    ymin, ymax = -1000, 3e5
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axvline(context.tdom_thresh, color="black", lw=0.9)
    ax.axhline(context.mirfp_thresh, color="black", lw=0.9)
    ax.fill_between(
        [xmin, context.tdom_thresh],
        context.mirfp_thresh,
        ymax,
        color=context.sample_colors[sample],
        alpha=0.06,
        zorder=0,
    )
    ax.xaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000]))
    ax.yaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000]))
    formatter = mticker.FuncFormatter(lambda value, pos: "0" if value == 0 else log_fmt(abs(value), pos))
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    sort_pct = pct(len(context.gated[sample]["sort"]), len(df_s))
    small_gate_label(ax, f"tdTomato-\nmiRFP703+\n{sort_pct:.1f}%")
    ax.set_xlabel("tdTomato fluorescence", fontsize=7)
    ax.set_ylabel("miRFP703 fluorescence", fontsize=7)
    configure_small_axes(ax)


def plot_distribution_ridgeline(
    ax: plt.Axes,
    context: PlotContext,
    channel: str,
    title: str,
    xlabel: str,
    threshold: float,
) -> None:
    order = ["WT", "RER", "TM"]
    offsets = np.arange(len(order) - 1, -1, -1, dtype=float)
    x_min, x_max = -0.2, 4.2
    for offset, sample in zip(offsets, order):
        centers, counts = log10_histogram(
            context.gated[sample]["singlets"][channel].values,
            x_min=x_min,
            x_max=x_max,
        )
        y = offset + counts * 0.78
        ax.fill_between(centers, offset, y, color=context.sample_colors[sample], alpha=0.48, linewidth=0)
        ax.plot(centers, y, color=context.sample_colors[sample], lw=1.0)
        ax.axhline(offset, color=context.sample_colors[sample], lw=0.65, alpha=0.8)
        ax.text(
            -0.03,
            offset,
            context.sample_labels[sample].replace(" (HeLa)", ""),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7,
            fontweight="bold",
            color=context.sample_colors[sample],
        )
    ax.axvline(np.log10(max(threshold, 1)), color="black", lw=0.8, ls="--")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlim(x_min, x_max)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_ylim(-0.12, offsets[0] + 0.9)
    configure_small_axes(ax)
    ax.spines["left"].set_visible(False)


def plot_panel_j(context: PlotContext) -> None:
    fig = plt.figure(figsize=(10.6, 8.0))
    gs = fig.add_gridspec(
        3,
        5,
        width_ratios=[1.0, 0.16, 1.0, 0.16, 1.0],
        height_ratios=[1.0, 1.0, 1.05],
        left=0.08,
        right=0.98,
        bottom=0.08,
        top=0.96,
        hspace=0.34,
        wspace=0.22,
    )
    samples = ["RER", "TM"]
    axes = {}
    for row, sample in enumerate(samples):
        color = context.sample_colors[sample]
        ax_cells = fig.add_subplot(gs[row, 0])
        ax_singlets = fig.add_subplot(gs[row, 2])
        ax_fluor = fig.add_subplot(gs[row, 4])
        axes[(row, 0)] = ax_cells
        axes[(row, 1)] = ax_singlets
        axes[(row, 2)] = ax_fluor

        density_scatter_colored(
            ax_cells,
            context.raw[sample][context.fsc_a] / 1e3,
            context.raw[sample][context.ssc_a] / 1e3,
            s=1.0,
        )
        ax_cells.plot(
            np.append(CELLS_X, CELLS_X[0]) / 1e3,
            np.append(CELLS_Y, CELLS_Y[0]) / 1e3,
            color="black",
            lw=1.0,
        )
        small_gate_label(ax_cells, f"Cells\n{pct(len(context.gated[sample]['cells']), len(context.raw[sample])):.1f}%")
        ax_cells.set_xlabel("FSC-A", fontsize=7)
        ax_cells.set_ylabel("SSC-A", fontsize=7)
        ax_cells.set_xlim(-5, 285)
        ax_cells.set_ylim(-5, 285)
        configure_small_axes(ax_cells)

        density_scatter_colored(
            ax_singlets,
            context.gated[sample]["cells"][context.fsc_a] / 1e3,
            context.gated[sample]["cells"][context.fsc_h] / 1e3,
            s=1.0,
        )
        ax_singlets.plot(
            np.append(SING_X, SING_X[0]) / 1e3,
            np.append(SING_Y, SING_Y[0]) / 1e3,
            color="black",
            lw=1.0,
        )
        small_gate_label(
            ax_singlets,
            f"Singlets\n{pct(len(context.gated[sample]['singlets']), len(context.gated[sample]['cells'])):.1f}%",
        )
        ax_singlets.set_xlabel("FSC-A", fontsize=7)
        ax_singlets.set_ylabel("FSC-H", fontsize=7)
        ax_singlets.set_xlim(-5, 285)
        ax_singlets.set_ylim(-5, 230)
        configure_small_axes(ax_singlets)

        plot_fluorescence_gate(ax_fluor, context, sample)

        ax_cells.text(
            -0.30,
            0.5,
            sample,
            transform=ax_cells.transAxes,
            ha="right",
            va="center",
            fontsize=12,
            fontweight="bold",
            color=color,
        )

    for row in range(2):
        for left_col, right_col in [(0, 1), (1, 2)]:
            left_box = axes[(row, left_col)].get_position()
            right_box = axes[(row, right_col)].get_position()
            gap_left = left_box.x1
            gap_right = right_box.x0
            gap_center = (gap_left + gap_right) / 2
            gap_width = gap_right - gap_left
            arrow_len = min(0.030, gap_width * 0.55)
            y_center = (left_box.y0 + left_box.y1) / 2
            arrow = FancyArrowPatch(
                (gap_center - arrow_len / 2, y_center),
                (gap_center + arrow_len / 2, y_center),
                transform=fig.transFigure,
                arrowstyle="->",
                mutation_scale=10,
                lw=1.2,
                color="black",
                clip_on=False,
            )
            fig.add_artist(arrow)

    ax_tdom = fig.add_subplot(gs[2, 0:2])
    ax_mirfp = fig.add_subplot(gs[2, 3:5])
    plot_distribution_ridgeline(
        ax_tdom,
        context,
        context.tdom,
        "tdTomato distribution",
        "tdTomato fluorescence",
        context.tdom_thresh,
    )
    plot_distribution_ridgeline(
        ax_mirfp,
        context,
        context.mirfp,
        "miRFP703 distribution",
        "miRFP703 fluorescence",
        context.mirfp_thresh,
    )
    fig.text(0.015, 0.965, "(A)", fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.335, "(B)", fontsize=13, fontweight="bold", ha="left", va="top")
    save_figure(fig, context.output_dir, "figure_gating_flow", context.formats)


class PlotContext:
    def __init__(
        self,
        raw: dict[str, pd.DataFrame],
        gated: dict[str, dict[str, pd.DataFrame]],
        output_dir: Path,
        formats: list[str],
        representative: str,
        channels: dict[str, str],
        tdom_thresh: float,
        mirfp_thresh: float,
        histogram_style: str,
    ) -> None:
        self.raw = raw
        self.gated = gated
        self.output_dir = output_dir
        self.formats = formats
        self.representative = representative
        self.fsc_a = channels["fsc_a"]
        self.fsc_h = channels["fsc_h"]
        self.ssc_a = channels["ssc_a"]
        self.tdom = channels["tdom"]
        self.mirfp = channels["mirfp"]
        self.tdom_thresh = tdom_thresh
        self.mirfp_thresh = mirfp_thresh
        self.histogram_style = histogram_style
        self.sample_colors = DEFAULT_SAMPLE_COLORS
        self.sample_labels = DEFAULT_SAMPLE_LABELS


PLOTTERS = {
    "A": plot_panel_a,
    "B": plot_panel_b,
    "C": plot_panel_c,
    "D": plot_panel_d,
    "E": plot_panel_e,
    "F": plot_panel_f,
    "G": plot_panel_g,
    "H": plot_panel_h,
    "I": plot_panel_i,
    "J": plot_panel_j,
}


def main() -> None:
    args = parse_args()
    configure_style(args.font)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = resolve_sample_paths(args)
    print("Using FCS files:")
    for sample in SAMPLES:
        print(f"  {sample}: {paths[sample]}")

    raw = {sample: load_fcs(path) for sample, path in paths.items()}
    print("Loaded events:")
    for sample in SAMPLES:
        print(f"  {sample}: {len(raw[sample])}")

    channels = {
        "fsc_a": args.fsc_a,
        "fsc_h": args.fsc_h,
        "ssc_a": args.ssc_a,
        "tdom": args.tdom,
        "mirfp": args.mirfp,
    }
    require_channels(raw, channels)

    gated, tdom_thresh, mirfp_thresh = gate_samples(raw, channels, args.threshold_percentile)
    print(f"Thresholds from WT {args.threshold_percentile:g}th percentile:")
    print(f"  tdTomato: {tdom_thresh:.2f}")
    print(f"  miRFP703: {mirfp_thresh:.2f}")

    save_summary(output_dir, gated, tdom_thresh, mirfp_thresh)
    print(f"  saved gating_summary.csv")

    context = PlotContext(
        raw=raw,
        gated=gated,
        output_dir=output_dir,
        formats=args.formats,
        representative=args.representative,
        channels=channels,
        tdom_thresh=tdom_thresh,
        mirfp_thresh=mirfp_thresh,
        histogram_style=args.histogram_style,
    )
    for figure in args.figures:
        PLOTTERS[figure](context)

    print(f"Done. Output directory: {output_dir}")


if __name__ == "__main__":
    main()
