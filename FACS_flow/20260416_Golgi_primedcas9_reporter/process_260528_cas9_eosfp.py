from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    def gaussian_filter(values, sigma=1.0):
        return values

try:
    import flowio
except ImportError:
    flowio = None


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "facs_meos_results"

SAMPLES = ("WT", "TM-MEOS")
FILES = {"WT": "Controls_WT.fcs", "TM-MEOS": "HELA_Cas9_TM-MEOS.fcs"}
SAMPLE_LABELS = {"WT": "WT negative", "TM-MEOS": "TM"}
SAMPLE_COLORS = {"WT": "#737373", "TM-MEOS": "#1565C0"}
SINGLE_PANEL_SIZE = (3.4, 2.5)

FSC_A = "FSC-A"
FSC_H = "FSC-H"
SSC_A = "SSC-A"
SSC_H = "SSC-H"
SSC_W = "SSC-W"
FLUOR_LABEL = "mEos"

# The Diva PDF uses a tightened viable-cell gate. These thresholds reproduce the
# exported table closely while keeping the same visual region.
CELLS_X = np.array([52, 52, 262, 262, 52]) * 1e3
CELLS_Y = np.array([25, 262, 262, 25, 25]) * 1e3

SING1_X = np.array([20, 45, 160, 220, 180]) * 1e3
SING1_Y = np.array([25, 15, 115, 145, 215]) * 1e3

SING2_X_MIN = 55e3
SING2_X_MAX = 208e3
SING2_Y_MIN = 0
SING2_Y_MAX = 42e3

# mEos+ gate drawn in 260528_H+A_100um_HELA_Cas9.pdf, plotted as FSC-A vs
# log-scaled FITC-A. This reproduces the Diva Dendra ve+ population.
MEOS_X = np.array([35, 190, 250, 45]) * 1e3
MEOS_LOG_Y = np.log10(np.array([3500, 15000, 100000, 120000]))
MEOS_HIST_REF = 5490.0


def meos_mask(df: pd.DataFrame) -> np.ndarray:
    points = np.column_stack([df[FSC_A], np.log10(np.clip(df["mEos FITC-A"], 1, None))])
    return MPath(np.column_stack([MEOS_X, MEOS_LOG_Y])).contains_points(points)


def load_fcs(path: Path) -> pd.DataFrame:
    if flowio is not None:
        fcs = flowio.FlowData(str(path))
        data = np.reshape(fcs.events, (-1, fcs.channel_count))
        columns = [
            fcs.channels[i]["pnn"] + (f"/{fcs.channels[i]['pns']}" if fcs.channels[i]["pns"] else "")
            for i in range(1, fcs.channel_count + 1)
        ]
    else:
        raw = path.read_bytes()
        text_start = int(raw[10:18])
        text_end = int(raw[18:26])
        text = raw[text_start : text_end + 1].decode("latin1")
        delimiter = text[0]
        parts = text[1:].split(delimiter)
        meta = {parts[i]: parts[i + 1] for i in range(0, len(parts) - 1, 2)}
        data_start = int(meta.get("$BEGINDATA", raw[26:34]))
        data_end = int(meta.get("$ENDDATA", raw[34:42]))
        total = int(meta["$TOT"])
        channels = int(meta["$PAR"])
        dtype = ">f4" if meta.get("$BYTEORD") == "4,3,2,1" else "<f4"
        data = np.frombuffer(raw[data_start : data_end + 1], dtype=dtype).astype(np.float32).reshape(total, channels)
        columns = []
        for i in range(1, channels + 1):
            pnn = meta[f"$P{i}N"]
            pns = meta.get(f"$P{i}S", "")
            columns.append(pnn + (f"/{pns}" if pns else ""))
    df = pd.DataFrame(data, columns=columns)
    fitc_cols = [col for col in df.columns if col == "FITC-A" or col.startswith("FITC-A/")]
    if not fitc_cols:
        raise ValueError(f"No FITC-A fluorescence channel found in {path}")
    return df.rename(columns={fitc_cols[0]: "mEos FITC-A"})


def polygon_mask(df: pd.DataFrame, x: np.ndarray, y: np.ndarray, xc: str, yc: str) -> np.ndarray:
    return MPath(np.column_stack([x, y])).contains_points(np.column_stack([df[xc], df[yc]]))


def percent(numerator: int, denominator: int) -> float:
    return round(100 * numerator / denominator, 3) if denominator else 0.0


def annotate_percent(ax: plt.Axes, value: float) -> None:
    ax.text(
        0.97,
        0.95,
        f"{value:.3g}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "#222222", "pad": 3, "alpha": 0.94},
    )


def density_scatter(ax: plt.Axes, x: pd.Series, y: pd.Series, bins: int = 120) -> None:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[finite]
    y_arr = y_arr[finite]
    hist, x_edges, y_edges = np.histogram2d(x_arr, y_arr, bins=bins)
    hist = gaussian_filter(hist.astype(float), sigma=1.4)
    x_idx = np.clip(np.searchsorted(x_edges, x_arr) - 1, 0, hist.shape[0] - 1)
    y_idx = np.clip(np.searchsorted(y_edges, y_arr) - 1, 0, hist.shape[1] - 1)
    density = hist[x_idx, y_idx]
    order = density.argsort()
    ax.scatter(x_arr[order], y_arr[order], c=density[order], s=3, cmap="viridis", linewidths=0, alpha=0.82, rasterized=True)


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.32)
    ax.tick_params(labelsize=10)
    ax.set_axisbelow(True)


def log_formatter(value: float, _position: int | None = None) -> str:
    if value <= 0:
        return "0"
    exponent = int(round(np.log10(value)))
    return f"$10^{{{exponent}}}$"


def gate_data(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    rows = []
    gated = {}
    for sample, df in raw.items():
        out = df.copy()
        out.insert(0, "Sample", sample)
        out.insert(1, "Event", np.arange(1, len(out) + 1))
        out["Cells_gate"] = polygon_mask(out, CELLS_X, CELLS_Y, FSC_A, SSC_A)
        out["Singlets1_gate"] = False
        cells = out[out["Cells_gate"]]
        out.loc[cells.index, "Singlets1_gate"] = polygon_mask(cells, SING1_X, SING1_Y, FSC_A, FSC_H)
        out["Singlets2_gate"] = False
        sing1 = out[out["Singlets1_gate"]]
        sing2_mask = (
            (sing1[SSC_W] >= SING2_X_MIN)
            & (sing1[SSC_W] <= SING2_X_MAX)
            & (sing1[SSC_H] >= SING2_Y_MIN)
            & (sing1[SSC_H] <= SING2_Y_MAX)
        )
        out.loc[sing1.index, "Singlets2_gate"] = sing2_mask.values
        out[f"{FLUOR_LABEL}_positive_gate"] = False
        sing2 = out[out["Singlets2_gate"]]
        out.loc[sing2.index, f"{FLUOR_LABEL}_positive_gate"] = meos_mask(sing2)
        gated[sample] = out

        n_all = len(out)
        n_cells = int(out["Cells_gate"].sum())
        n_sing1 = int(out["Singlets1_gate"].sum())
        n_sing2 = int(out["Singlets2_gate"].sum())
        n_pos = int(out[f"{FLUOR_LABEL}_positive_gate"].sum())
        rows.append(
            {
                "Sample": sample,
                "All events": n_all,
                "Cells": n_cells,
                "Cells % of all": percent(n_cells, n_all),
                "Singlets1": n_sing1,
                "Singlets1 % of cells": percent(n_sing1, n_cells),
                "Singlets2": n_sing2,
                "Singlets2 % of singlets1": percent(n_sing2, n_sing1),
                f"{FLUOR_LABEL}+ singlets2": n_pos,
                f"{FLUOR_LABEL}+ % of singlets2": percent(n_pos, n_sing2),
                f"{FLUOR_LABEL} histogram reference": MEOS_HIST_REF,
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "gating_summary.csv", index=False)
    return gated


def save_event_csvs(gated: dict[str, pd.DataFrame]) -> None:
    frames = []
    for sample, df in gated.items():
        df.to_csv(OUTPUT_DIR / f"{sample}_all_events_with_gates.csv", index=False)
        df[df[f"{FLUOR_LABEL}_positive_gate"]].to_csv(OUTPUT_DIR / f"{sample}_{FLUOR_LABEL}_positive_events.csv", index=False)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv(OUTPUT_DIR / "all_samples_events_with_gates.csv", index=False)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_gating(gated: dict[str, pd.DataFrame]) -> None:
    for sample in SAMPLES:
        df = gated[sample]
        cells = df[df["Cells_gate"]]
        sing1 = df[df["Singlets1_gate"]]

        fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
        fig.subplots_adjust(left=0.18, bottom=0.18, right=0.97, top=0.84)
        density_scatter(ax, df[FSC_A] / 1e3, df[SSC_A] / 1e3)
        ax.plot(np.r_[CELLS_X, CELLS_X[0]] / 1e3, np.r_[CELLS_Y, CELLS_Y[0]] / 1e3, color="#222222", lw=1.4)
        annotate_percent(ax, percent(int(df["Cells_gate"].sum()), len(df)))
        ax.set_title(f"{SAMPLE_LABELS[sample]} cells gate")
        ax.set_xlabel("FSC-A (x1000)")
        ax.set_ylabel("SSC-A (x1000)")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 285)
        style_axis(ax)
        save_fig(fig, f"{sample}_cells_gate")

        fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
        fig.subplots_adjust(left=0.18, bottom=0.18, right=0.97, top=0.84)
        density_scatter(ax, cells[FSC_A] / 1e3, cells[FSC_H] / 1e3)
        ax.plot(np.r_[SING1_X, SING1_X[0]] / 1e3, np.r_[SING1_Y, SING1_Y[0]] / 1e3, color="#222222", lw=1.4)
        annotate_percent(ax, percent(int(df["Singlets1_gate"].sum()), len(cells)))
        ax.set_title(f"{SAMPLE_LABELS[sample]} singlets gate")
        ax.set_xlabel("FSC-A (x1000)")
        ax.set_ylabel("FSC-H (x1000)")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 230)
        style_axis(ax)
        save_fig(fig, f"{sample}_singlets1_gate")

        fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
        fig.subplots_adjust(left=0.18, bottom=0.18, right=0.97, top=0.84)
        density_scatter(ax, sing1[SSC_W] / 1e3, sing1[SSC_H] / 1e3)
        x = np.array([SING2_X_MIN, SING2_X_MAX, SING2_X_MAX, SING2_X_MIN, SING2_X_MIN]) / 1e3
        y = np.array([SING2_Y_MIN, SING2_Y_MIN, SING2_Y_MAX, SING2_Y_MAX, SING2_Y_MIN]) / 1e3
        ax.plot(x, y, color="#222222", lw=1.4)
        annotate_percent(ax, percent(int(df["Singlets2_gate"].sum()), len(sing1)))
        ax.set_title(f"{SAMPLE_LABELS[sample]} singlets2 gate")
        ax.set_xlabel("SSC-W (x1000)")
        ax.set_ylabel("SSC-H (x1000)")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 230)
        style_axis(ax)
        save_fig(fig, f"{sample}_singlets2_gate")


def plot_fluorescence_gates(gated: dict[str, pd.DataFrame]) -> None:
    gate_x = np.r_[MEOS_X, MEOS_X[0]]
    gate_y = np.power(10, np.r_[MEOS_LOG_Y, MEOS_LOG_Y[0]])
    for sample in SAMPLES:
        df = gated[sample]
        sing2 = df[df["Singlets2_gate"]]
        positive = sing2[f"{FLUOR_LABEL}_positive_gate"]

        fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
        fig.subplots_adjust(left=0.18, bottom=0.18, right=0.97, top=0.84)
        ax.scatter(sing2[FSC_A] / 1e3, np.clip(sing2["mEos FITC-A"], 1, None), s=3, c="#bdbdbd", linewidths=0, alpha=0.42, rasterized=True)
        ax.scatter(sing2.loc[positive, FSC_A] / 1e3, np.clip(sing2.loc[positive, "mEos FITC-A"], 1, None), s=10, c=SAMPLE_COLORS[sample], linewidths=0, alpha=0.95, rasterized=True)
        ax.plot(gate_x / 1e3, gate_y, color="#222222", lw=1.4)
        annotate_percent(ax, percent(int(positive.sum()), len(sing2)))
        ax.set_yscale("log")
        ax.set_xlim(-5, 285)
        ax.set_ylim(100, 2e5)
        ax.yaxis.set_major_locator(mticker.FixedLocator([100, 1000, 10000, 100000]))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(log_formatter))
        ax.set_title(f"{SAMPLE_LABELS[sample]} {FLUOR_LABEL}+ gate")
        ax.set_xlabel("FSC-A (x1000)")
        ax.set_ylabel(f"{FLUOR_LABEL} FITC-A")
        style_axis(ax)
        save_fig(fig, f"{sample}_{FLUOR_LABEL}_fluorescence_gate")


def symlog_hist(values: pd.Series, bins: int = 100) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    values = np.clip(values, -1000, 3e5)

    def transform(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log10(1 + np.abs(x) / 10)

    def inverse(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * 10 * (np.power(10, np.abs(x)) - 1)

    edges_t = np.linspace(transform(np.array([-1000]))[0], transform(np.array([3e5]))[0], bins + 1)
    counts, _ = np.histogram(transform(values), bins=edges_t)
    counts = counts / counts.max() if counts.max() else counts
    centers = inverse((edges_t[:-1] + edges_t[1:]) / 2)
    return centers, counts


def plot_histogram(gated: dict[str, pd.DataFrame]) -> None:
    rows = []
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.18, bottom=0.20, right=0.68, top=0.82)
    offsets = {"WT": 1.0, "TM-MEOS": 0.0}
    for sample in SAMPLES:
        sing2 = gated[sample][gated[sample]["Singlets2_gate"]]
        centers, counts = symlog_hist(sing2["mEos FITC-A"])
        rows.extend({"Sample": sample, f"{FLUOR_LABEL} FITC-A bin center": c, "Normalised count": n} for c, n in zip(centers, counts))
        y = offsets[sample] + counts * 0.82
        ax.fill_between(centers, offsets[sample], y, color=SAMPLE_COLORS[sample], alpha=0.25, linewidth=0)
        ax.plot(centers, y, color=SAMPLE_COLORS[sample], lw=1.7, label=SAMPLE_LABELS[sample])
        ax.axhline(offsets[sample], color=SAMPLE_COLORS[sample], lw=0.8, alpha=0.75)
    ax.axvline(MEOS_HIST_REF, color="#222222", lw=1.2, ls="--", label=f"{FLUOR_LABEL} gate reference")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-1000, 3e5)
    ax.xaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000, 100000]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, pos: "0" if value == 0 else log_formatter(abs(value), pos)))
    ax.set_yticks([])
    ax.set_xlabel(f"{FLUOR_LABEL} FITC-A")
    ax.set_ylabel("Normalised count (offset)")
    ax.set_title(f"{FLUOR_LABEL} expression in singlets2")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    style_axis(ax)
    save_fig(fig, f"{FLUOR_LABEL}_histogram_overlay")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{FLUOR_LABEL}_histogram_data.csv", index=False)


def plot_bar_chart(gated: dict[str, pd.DataFrame]) -> None:
    rows = []
    for sample in ("TM-MEOS",):
        df = gated[sample]
        sing2 = int(df["Singlets2_gate"].sum())
        positives = int(df[f"{FLUOR_LABEL}_positive_gate"].sum())
        rows.append({"Sample": sample, f"{FLUOR_LABEL}+ singlets2": positives, "Singlets2": sing2, f"{FLUOR_LABEL}+ % of singlets2": percent(positives, sing2)})
    bar_data = pd.DataFrame(rows)
    bar_data.to_csv(OUTPUT_DIR / f"{FLUOR_LABEL}_positive_bar_data.csv", index=False)

    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.18, bottom=0.20, right=0.97, top=0.82)
    value = float(bar_data[f"{FLUOR_LABEL}+ % of singlets2"].iloc[0])
    ax.bar([0], [value], width=0.44, color=SAMPLE_COLORS["TM-MEOS"], edgecolor="none", alpha=0.86)
    ax.text(0, value + 0.02, f"{value:.3g}%", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_xticks([0])
    ax.set_xticklabels(["TM-MEOS"])
    ax.set_ylabel(f"{FLUOR_LABEL}+ (% of singlets2)")
    ax.set_ylim(0, max(0.35, value * 1.5))
    ax.set_title(f"{FLUOR_LABEL}+ sortable population")
    style_axis(ax)
    save_fig(fig, f"{FLUOR_LABEL}_positive_bar_chart")


def plot_gating_flow(gated: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=(10.8, 6.8))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.82], hspace=0.48, wspace=0.58)
    flow_samples = ("WT", "TM-MEOS")
    gate_x = np.r_[MEOS_X, MEOS_X[0]]
    gate_y = np.power(10, np.r_[MEOS_LOG_Y, MEOS_LOG_Y[0]])

    axes_by_row = []
    for row, sample in enumerate(flow_samples):
        df = gated[sample]
        cells = df[df["Cells_gate"]]
        sing2 = df[df["Singlets2_gate"]]
        positive = sing2[f"{FLUOR_LABEL}_positive_gate"]
        row_axes = [fig.add_subplot(grid[row, col]) for col in range(3)]
        axes_by_row.append(row_axes)

        ax = row_axes[0]
        density_scatter(ax, df[FSC_A] / 1e3, df[SSC_A] / 1e3)
        ax.plot(np.r_[CELLS_X, CELLS_X[0]] / 1e3, np.r_[CELLS_Y, CELLS_Y[0]] / 1e3, color="#111111", lw=1.2)
        annotate_percent(ax, percent(int(df["Cells_gate"].sum()), len(df)))
        ax.set_xlabel("FSC-A")
        ax.set_ylabel("SSC-A")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 285)
        ax.text(-0.37, 0.5, SAMPLE_LABELS[sample], transform=ax.transAxes, ha="right", va="center", color=SAMPLE_COLORS[sample], fontsize=13, fontweight="bold")
        style_axis(ax)

        ax = row_axes[1]
        density_scatter(ax, cells[FSC_A] / 1e3, cells[FSC_H] / 1e3)
        ax.plot(np.r_[SING1_X, SING1_X[0]] / 1e3, np.r_[SING1_Y, SING1_Y[0]] / 1e3, color="#111111", lw=1.2)
        annotate_percent(ax, percent(int(df["Singlets1_gate"].sum()), len(cells)))
        ax.set_xlabel("FSC-A")
        ax.set_ylabel("FSC-H")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 230)
        style_axis(ax)

        ax = row_axes[2]
        ax.scatter(
            sing2[FSC_A] / 1e3,
            np.clip(sing2["mEos FITC-A"], 1, None),
            s=2.5,
            c="#bdbdbd",
            linewidths=0,
            alpha=0.35,
            rasterized=True,
        )
        ax.scatter(
            sing2.loc[positive, FSC_A] / 1e3,
            np.clip(sing2.loc[positive, "mEos FITC-A"], 1, None),
            s=10,
            c=SAMPLE_COLORS[sample],
            linewidths=0,
            alpha=0.95,
            rasterized=True,
        )
        ax.plot(gate_x / 1e3, gate_y, color="#111111", lw=1.2)
        annotate_percent(ax, percent(int(positive.sum()), len(sing2)))
        ax.set_yscale("log")
        ax.set_xlim(-5, 285)
        ax.set_ylim(100, 2e5)
        ax.yaxis.set_major_locator(mticker.FixedLocator([100, 1000, 10000, 100000]))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(log_formatter))
        ax.set_xlabel("FSC-A")
        ax.set_ylabel(f"{FLUOR_LABEL} fluorescence")
        style_axis(ax)

    for row_axes in axes_by_row:
        for left_ax, right_ax in zip(row_axes[:2], row_axes[1:]):
            left = left_ax.get_position()
            right = right_ax.get_position()
            gutter_width = right.x0 - left.x1
            gutter_mid = left.x1 + gutter_width * 0.36
            y_mid = (left.y0 + left.y1) / 2
            start = (gutter_mid - gutter_width * 0.10, y_mid)
            end = (gutter_mid + gutter_width * 0.10, y_mid)
            plt.annotate(
                "",
                xy=end,
                xytext=start,
                xycoords=fig.transFigure,
                textcoords=fig.transFigure,
                arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#111111"},
            )

    hist_ax = fig.add_subplot(grid[2, 1:])
    offsets = {"WT": 1.0, "TM-MEOS": 0.0}
    for sample in flow_samples:
        sing2 = gated[sample][gated[sample]["Singlets2_gate"]]
        centers, counts = symlog_hist(sing2["mEos FITC-A"])
        y = offsets[sample] + counts * 0.75
        hist_ax.fill_between(centers, offsets[sample], y, color=SAMPLE_COLORS[sample], alpha=0.28, linewidth=0)
        hist_ax.plot(centers, y, color=SAMPLE_COLORS[sample], lw=1.7, label=SAMPLE_LABELS[sample])
        hist_ax.axhline(offsets[sample], color=SAMPLE_COLORS[sample], lw=0.8, alpha=0.75)
        hist_ax.text(18, offsets[sample] + 0.06, SAMPLE_LABELS[sample], ha="left", va="bottom", color=SAMPLE_COLORS[sample], fontsize=10, fontweight="bold")
    hist_ax.axvline(MEOS_HIST_REF, color="#111111", lw=1.1, ls="--", label=f"{FLUOR_LABEL} gate reference")
    hist_ax.set_xscale("symlog", linthresh=10)
    hist_ax.set_xlim(0, 2e4)
    hist_ax.xaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000]))
    hist_ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, pos: "0" if value == 0 else log_formatter(abs(value), pos)))
    hist_ax.set_yticks([])
    hist_ax.set_xlabel(f"{FLUOR_LABEL} fluorescence")
    hist_ax.set_ylabel("Normalised count (offset)")
    hist_ax.set_title(f"{FLUOR_LABEL} distribution", fontweight="bold")
    style_axis(hist_ax)

    fig.text(0.02, 0.96, "(A)", fontsize=14, fontweight="bold")
    fig.text(0.02, 0.31, "(B)", fontsize=14, fontweight="bold")
    fig.savefig(OUTPUT_DIR / "figure_gating_flow.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "figure_gating_flow.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    raw = {sample: load_fcs(BASE_DIR / FILES[sample]) for sample in SAMPLES}
    gated = gate_data(raw)
    save_event_csvs(gated)
    plot_gating(gated)
    plot_fluorescence_gates(gated)
    plot_histogram(gated)
    plot_bar_chart(gated)
    plot_gating_flow(gated)
    print(f"Done: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
