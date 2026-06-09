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

SAMPLES = ("WT", "RER")
FILES = {"WT": "Controls_WT.fcs", "RER": "THP-1_RER.fcs"}
SAMPLE_LABELS = {"WT": "WT negative", "RER": "RER"}
SAMPLE_COLORS = {"WT": "#737373", "RER": "#8E5EA2"}
SINGLE_PANEL_SIZE = (3.4, 2.5)

FSC_A = "FSC-A"
FSC_H = "FSC-H"
SSC_A = "SSC-A"
FITC = "FITC-A/GFP_THP"
FLUOR_LABEL = "mEos"

# Gates digitised from 260526_HX_HeLa.pdf.
CELLS_X = np.array([50, 60, 145, 225, 246, 235, 145, 60]) * 1e3
CELLS_Y = np.array([48, 25, 22, 55, 240, 250, 255, 70]) * 1e3
SING_X = np.array([40, 65, 145, 255, 145]) * 1e3
SING_Y = np.array([58, 25, 95, 158, 210]) * 1e3

# Fixed mEos threshold for histogram-style reporting. Set above the highest
# WT event retained by the scatter/singlet gates.
MEOS_THRESHOLD = 700.0


def load_fcs(path: Path) -> pd.DataFrame:
    if flowio is not None:
        fcs = flowio.FlowData(str(path))
        data = np.reshape(fcs.events, (-1, fcs.channel_count))
        columns = [
            fcs.channels[i]["pnn"] + (f"/{fcs.channels[i]['pns']}" if fcs.channels[i]["pns"] else "")
            for i in range(1, fcs.channel_count + 1)
        ]
        return pd.DataFrame(data, columns=columns)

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
    return pd.DataFrame(data, columns=columns)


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
    ax.scatter(
        x_arr[order],
        y_arr[order],
        c=density[order],
        s=3,
        cmap="viridis",
        linewidths=0,
        alpha=0.82,
        rasterized=True,
    )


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
        out["Singlets_gate"] = False
        cells = out[out["Cells_gate"]]
        out.loc[cells.index, "Singlets_gate"] = polygon_mask(cells, SING_X, SING_Y, FSC_A, FSC_H)
        out[f"{FLUOR_LABEL}_positive_gate"] = False
        singlets = out[out["Singlets_gate"]]
        out.loc[singlets.index, f"{FLUOR_LABEL}_positive_gate"] = (singlets[FITC] >= MEOS_THRESHOLD).values
        gated[sample] = out

        n_all = len(out)
        n_cells = int(out["Cells_gate"].sum())
        n_singlets = int(out["Singlets_gate"].sum())
        n_positive = int(out[f"{FLUOR_LABEL}_positive_gate"].sum())
        rows.append(
            {
                "Sample": sample,
                "All events": n_all,
                "Cells": n_cells,
                "Cells % of all": percent(n_cells, n_all),
                "Singlets": n_singlets,
                "Singlets % of cells": percent(n_singlets, n_cells),
                f"{FLUOR_LABEL}+ singlets": n_positive,
                f"{FLUOR_LABEL}+ % of singlets": percent(n_positive, n_singlets),
                f"{FLUOR_LABEL} threshold": MEOS_THRESHOLD,
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "gating_summary.csv", index=False)
    return gated


def save_event_csvs(gated: dict[str, pd.DataFrame]) -> None:
    combined = []
    for sample, df in gated.items():
        df.to_csv(OUTPUT_DIR / f"{sample}_all_events_with_gates.csv", index=False)
        df[df[f"{FLUOR_LABEL}_positive_gate"]].to_csv(OUTPUT_DIR / f"{sample}_{FLUOR_LABEL}_positive_events.csv", index=False)
        combined.append(df)
    pd.concat(combined, ignore_index=True).to_csv(OUTPUT_DIR / "all_samples_events_with_gates.csv", index=False)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_gating(gated: dict[str, pd.DataFrame]) -> None:
    for sample in SAMPLES:
        df = gated[sample]
        cells = df[df["Cells_gate"]]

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
        ax.plot(np.r_[SING_X, SING_X[0]] / 1e3, np.r_[SING_Y, SING_Y[0]] / 1e3, color="#222222", lw=1.4)
        annotate_percent(ax, percent(int(df["Singlets_gate"].sum()), len(cells)))
        ax.set_title(f"{SAMPLE_LABELS[sample]} singlets gate")
        ax.set_xlabel("FSC-A (x1000)")
        ax.set_ylabel("FSC-H (x1000)")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 230)
        style_axis(ax)
        save_fig(fig, f"{sample}_singlets_gate")


def plot_fluorescence_gates(gated: dict[str, pd.DataFrame]) -> None:
    for sample in SAMPLES:
        df = gated[sample]
        singlets = df[df["Singlets_gate"]]
        positive = singlets[f"{FLUOR_LABEL}_positive_gate"]

        fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
        fig.subplots_adjust(left=0.18, bottom=0.18, right=0.97, top=0.84)
        ax.scatter(
            np.clip(singlets[FITC], 1, None),
            singlets[SSC_A] / 1e3,
            s=3,
            c="#bdbdbd",
            linewidths=0,
            alpha=0.42,
            rasterized=True,
        )
        ax.scatter(
            np.clip(singlets.loc[positive, FITC], 1, None),
            singlets.loc[positive, SSC_A] / 1e3,
            s=10,
            c=SAMPLE_COLORS[sample],
            linewidths=0,
            alpha=0.95,
            rasterized=True,
        )
        ax.axvline(MEOS_THRESHOLD, color="#222222", lw=1.4, ls="--")
        annotate_percent(ax, percent(int(positive.sum()), len(singlets)))
        ax.set_xscale("log")
        ax.set_xlim(10, 3e5)
        ax.set_ylim(-5, 285)
        ax.xaxis.set_major_locator(mticker.FixedLocator([10, 100, 1000, 10000, 100000]))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(log_formatter))
        ax.set_title(f"{SAMPLE_LABELS[sample]} {FLUOR_LABEL}+ gate")
        ax.set_xlabel(f"{FLUOR_LABEL} FITC-A")
        ax.set_ylabel("SSC-A (x1000)")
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
    offsets = {"WT": 1.0, "RER": 0.0}
    for sample in SAMPLES:
        singlets = gated[sample][gated[sample]["Singlets_gate"]]
        centers, counts = symlog_hist(singlets[FITC])
        rows.extend({"Sample": sample, f"{FLUOR_LABEL} FITC-A bin center": c, "Normalised count": n} for c, n in zip(centers, counts))
        y = offsets[sample] + counts * 0.82
        ax.fill_between(centers, offsets[sample], y, color=SAMPLE_COLORS[sample], alpha=0.25, linewidth=0)
        ax.plot(centers, y, color=SAMPLE_COLORS[sample], lw=1.7, label=SAMPLE_LABELS[sample])
        ax.axhline(offsets[sample], color=SAMPLE_COLORS[sample], lw=0.8, alpha=0.75)
    ax.axvline(MEOS_THRESHOLD, color="#222222", lw=1.2, ls="--", label=f"{FLUOR_LABEL}+ gate")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-1000, 3e5)
    ax.xaxis.set_major_locator(mticker.FixedLocator([0, 100, 1000, 10000, 100000]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, pos: "0" if value == 0 else log_formatter(abs(value), pos)))
    ax.set_yticks([])
    ax.set_xlabel(f"{FLUOR_LABEL} FITC-A")
    ax.set_ylabel("Normalised count (offset)")
    ax.set_title(f"{FLUOR_LABEL} expression in singlets")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    style_axis(ax)
    save_fig(fig, f"{FLUOR_LABEL}_histogram_overlay")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{FLUOR_LABEL}_histogram_data.csv", index=False)


def plot_bar_chart(gated: dict[str, pd.DataFrame]) -> None:
    df = gated["RER"]
    singlets = int(df["Singlets_gate"].sum())
    positives = int(df[f"{FLUOR_LABEL}_positive_gate"].sum())
    value = percent(positives, singlets)
    pd.DataFrame(
        [{"Sample": "RER", f"{FLUOR_LABEL}+ singlets": positives, "Singlets": singlets, f"{FLUOR_LABEL}+ % of singlets": value}]
    ).to_csv(OUTPUT_DIR / f"{FLUOR_LABEL}_positive_bar_data.csv", index=False)

    fig, ax = plt.subplots(figsize=SINGLE_PANEL_SIZE)
    fig.subplots_adjust(left=0.18, bottom=0.20, right=0.97, top=0.82)
    bars = ax.bar([0], [value], width=0.44, color=SAMPLE_COLORS["RER"], edgecolor="none", alpha=0.86)
    ax.text(0, bars[0].get_height() + 0.02, f"{value:.3g}%", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_xticks([0])
    ax.set_xticklabels(["RER"])
    ax.set_ylabel(f"{FLUOR_LABEL}+ (% of singlets)")
    ax.set_ylim(0, max(0.35, value * 1.5))
    ax.set_title(f"{FLUOR_LABEL}+ sortable population")
    style_axis(ax)
    save_fig(fig, f"{FLUOR_LABEL}_positive_bar_chart")


def plot_gating_flow(gated: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=(10.8, 6.8))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.82], hspace=0.48, wspace=0.58)
    flow_samples = ("WT", "RER")
    axes_by_row = []
    for row, sample in enumerate(flow_samples):
        df = gated[sample]
        cells = df[df["Cells_gate"]]
        singlets = df[df["Singlets_gate"]]
        positive = singlets[f"{FLUOR_LABEL}_positive_gate"]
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
        ax.plot(np.r_[SING_X, SING_X[0]] / 1e3, np.r_[SING_Y, SING_Y[0]] / 1e3, color="#111111", lw=1.2)
        annotate_percent(ax, percent(int(df["Singlets_gate"].sum()), len(cells)))
        ax.set_xlabel("FSC-A")
        ax.set_ylabel("FSC-H")
        ax.set_xlim(-5, 285)
        ax.set_ylim(-5, 230)
        style_axis(ax)

        ax = row_axes[2]
        ax.scatter(np.clip(singlets[FITC], 1, None), singlets[SSC_A] / 1e3, s=2.5, c="#bdbdbd", linewidths=0, alpha=0.35, rasterized=True)
        ax.scatter(np.clip(singlets.loc[positive, FITC], 1, None), singlets.loc[positive, SSC_A] / 1e3, s=10, c=SAMPLE_COLORS[sample], linewidths=0, alpha=0.95, rasterized=True)
        ax.axvline(MEOS_THRESHOLD, color="#111111", lw=1.2, ls="--")
        annotate_percent(ax, percent(int(positive.sum()), len(singlets)))
        ax.set_xscale("log")
        ax.set_xlim(10, 3e5)
        ax.set_ylim(-5, 285)
        ax.xaxis.set_major_locator(mticker.FixedLocator([10, 100, 1000, 10000, 100000]))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(log_formatter))
        ax.set_xlabel(f"{FLUOR_LABEL} fluorescence")
        ax.set_ylabel("SSC-A")
        style_axis(ax)

    for row_axes in axes_by_row:
        for left_ax, right_ax in zip(row_axes[:2], row_axes[1:]):
            left = left_ax.get_position()
            right = right_ax.get_position()
            gutter_width = right.x0 - left.x1
            gutter_mid = left.x1 + gutter_width * 0.36
            y_mid = (left.y0 + left.y1) / 2
            plt.annotate(
                "",
                xy=(gutter_mid + gutter_width * 0.10, y_mid),
                xytext=(gutter_mid - gutter_width * 0.10, y_mid),
                xycoords=fig.transFigure,
                textcoords=fig.transFigure,
                arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#111111"},
            )

    hist_ax = fig.add_subplot(grid[2, 1:])
    offsets = {"WT": 1.0, "RER": 0.0}
    for sample in flow_samples:
        singlets = gated[sample][gated[sample]["Singlets_gate"]]
        centers, counts = symlog_hist(singlets[FITC])
        y = offsets[sample] + counts * 0.75
        hist_ax.fill_between(centers, offsets[sample], y, color=SAMPLE_COLORS[sample], alpha=0.28, linewidth=0)
        hist_ax.plot(centers, y, color=SAMPLE_COLORS[sample], lw=1.7)
        hist_ax.axhline(offsets[sample], color=SAMPLE_COLORS[sample], lw=0.8, alpha=0.75)
        hist_ax.text(18, offsets[sample] + 0.06, SAMPLE_LABELS[sample], ha="left", va="bottom", color=SAMPLE_COLORS[sample], fontsize=10, fontweight="bold")
    hist_ax.axvline(MEOS_THRESHOLD, color="#111111", lw=1.1, ls="--")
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
