"""
PHOCl-Cas9 linker photoconversion analysis pipeline.

This is adapted from the mEos prime-conversion pipeline, but lives in this
folder and does not modify the mEos analysis project.

Default run:
    python app.py --lif Project004.lif

Useful first pass:
    python app.py --lif Project004.lif --list-series

Outputs:
    tiffs/      max-projection TIFFs
    results/    per-FOV CSVs and summaries
    qc/         per-FOV foreground/background QC montage PNGs
    figures/    linker comparison figures
"""

import argparse
import glob
import json
import os
import re
import sys
import warnings

import matplotlib

try:
    matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage import measure, segmentation
from skimage.segmentation import find_boundaries

warnings.filterwarnings("ignore")

from make_figures_initial_norm import make_figures

try:
    from cellpose import models as cp_models

    CELLPOSE_OK = True
except ImportError:
    CELLPOSE_OK = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
TIFF_DIR = os.path.join(BASE_DIR, "tiffs")
QC_DIR = os.path.join(BASE_DIR, "qc")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
for out_dir in [RESULTS_DIR, TIFF_DIR, QC_DIR, FIGURES_DIR]:
    os.makedirs(out_dir, exist_ok=True)

MASTER_CSV = os.path.join(RESULTS_DIR, "all_cells.csv")

CP_MODEL = "cyto2"
CP_DIAMETER = 0
CP_FLOW_THRESH = 0.4
CP_CELLPROB = 0.0
USE_GPU = False
BG_PERCENTILE = 5
FG_MIN_AREA_PX = 500
FG_SMOOTH_SIGMA = 2.0
MIN_AREA_PX = 40
MAX_AREA_PX = 20000

LINKERS = ("GS", "GC", "GFP", "D3")
EXCLUDED_FOVS = {("GFP", "FOV2")}
TIMEPOINT_ALIASES = {
    "pre": ("pre",),
    "post": ("post",),
    "pc": ("pc", "fc", "photoconversion"),
}
CHANNELS = {"green": 0, "gray": 1, "red": 2}

green_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "black_green", ["black", "#00ff00"]
)
red_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "black_red", ["black", "#ff0000"]
)


def clean_name(text):
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(text)).strip("_")


def fov_sort_key(fov):
    match = re.search(r"(\d+)$", str(fov))
    return int(match.group(1)) if match else 999


def normalize_timepoint(name):
    low = name.lower()
    for timepoint, aliases in TIMEPOINT_ALIASES.items():
        if any(re.search(rf"(^|[_\W]){re.escape(alias)}([_\W]|$)", low) for alias in aliases):
            return timepoint
    return None


def normalize_linker(name, context=""):
    blob = f"{context} {name}".lower()
    if "gfp" in blob:
        return "GFP"
    for linker in ("GS", "GC", "D3"):
        if re.search(rf"(^|[^a-z0-9]){linker.lower()}([^a-z0-9]|$)", blob):
            return linker
    return None


def normalize_fov(name):
    match = re.search(r"fov[_\s-]*(\d+)", name, re.IGNORECASE)
    return f"FOV{match.group(1)}" if match else None


def iter_leaf_series(lif):
    return [(idx, img["name"]) for idx, img in enumerate(lif.image_list)]


def print_series(series):
    print(f"\nFound {len(series)} image series:")
    for idx, name in series:
        print(f"  [{idx:02d}] {name}")


def parse_lif(lif_path):
    try:
        from readlif.reader import LifFile
    except ImportError:
        sys.exit("readlif is required. Install it in the environment that runs this script.")

    lif = LifFile(lif_path)
    series = iter_leaf_series(lif)
    print_series(series)

    candidates = []
    negative = []
    for idx, name in series:
        parts = re.split(r"[\\/]+", name)
        leaf = parts[-1]
        context = " ".join(parts[:-1])
        linker = normalize_linker(leaf, context)
        timepoint = normalize_timepoint(leaf)
        fov = normalize_fov(leaf)

        if not linker or not timepoint:
            continue
        if "negative" in name.lower():
            negative.append((idx, name))
            continue

        candidates.append(
            {
                "idx": idx,
                "name": name,
                "leaf": leaf,
                "context": context,
                "linker": linker,
                "timepoint": timepoint,
                "fov": fov,
            }
        )

    grouped = {linker: {} for linker in LINKERS}
    for row in candidates:
        if row["fov"] is None:
            # The top-level D3 set is named pre_D3 / photoconversion / post_D3
            # with no explicit FOV token. Keep those timepoints together so
            # they become D3 FOV1 below.
            row["fov"] = "TOP1"

        entry = grouped[row["linker"]].setdefault(row["fov"], {"series": {}})
        entry["series"][row["timepoint"]] = row["idx"]
        entry.setdefault("names", {})[row["timepoint"]] = row["name"]

    # Experiment-specific D3 cleanup: top-level pre_D3/post_D3 are the first
    # D3 replicate; D3_linker_negative is ignored by default above; the two
    # positive D3 FOVs become FOV2 and FOV3.
    d3 = grouped["D3"]
    top_level_d3 = next(
        (
            data
            for fov, data in d3.items()
            if str(fov).startswith("TOP") and data.get("names", {}).get("pre", "").lower().endswith("pre_d3")
        ),
        None,
    )
    if top_level_d3 is not None:
        positives = [
            (fov, data)
            for fov, data in sorted(d3.items(), key=lambda item: fov_sort_key(item[0]))
            if "positive" in " ".join(data.get("names", {}).values()).lower()
        ]
        grouped["D3"] = {"FOV1": top_level_d3}
        if positives:
            for i, (_, data) in enumerate(positives, start=2):
                grouped["D3"][f"FOV{i}"] = data

    complete = {}
    print("\nInferred linker/FOV structure:")
    for linker in LINKERS:
        complete[linker] = {}
        for fov, data in sorted(grouped[linker].items(), key=lambda item: fov_sort_key(item[0])):
            if (linker, fov) in EXCLUDED_FOVS:
                print(f"  {linker} {fov}: excluded by analysis rule")
                continue
            series_map = data["series"]
            status = "complete" if {"pre", "post"}.issubset(series_map) else "incomplete"
            print(f"  {linker} {fov}: {status}")
            for timepoint in ("pre", "pc", "post"):
                if timepoint in series_map:
                    print(f"      {timepoint}: [{series_map[timepoint]:02d}] {data['names'][timepoint]}")
            if status == "complete":
                complete[linker][fov] = data

    if negative:
        print("\nDetected but excluded by default because it looks like a negative control:")
        for idx, name in negative:
            print(f"  [{idx:02d}] {name}")

    return lif, complete


def get_maxproj(lif, series_idx, channel):
    img = lif.get_image(series_idx)
    frames = [np.array(img.get_frame(z=z, t=0, c=channel)) for z in range(img.nz)]
    return np.max(np.stack(frames), axis=0).astype(np.float32)


def extract_tiffs(lif, grouped):
    images = {}
    for linker, fovs in grouped.items():
        images[linker] = {}
        cond_dir = os.path.join(TIFF_DIR, linker)
        os.makedirs(cond_dir, exist_ok=True)
        for fov, data in sorted(fovs.items(), key=lambda item: fov_sort_key(item[0])):
            per_fov = {}
            for timepoint in ("pre", "post"):
                idx = data["series"][timepoint]
                for ch_name, ch_idx in CHANNELS.items():
                    key = f"{timepoint}_{ch_name}"
                    tif_path = os.path.join(cond_dir, f"{fov}_{key}.tif")
                    if os.path.exists(tif_path):
                        arr = tifffile.imread(tif_path).astype(np.float32)
                    else:
                        arr = get_maxproj(lif, idx, ch_idx)
                        tifffile.imwrite(tif_path, arr.astype(np.uint16))
                    per_fov[key] = arr
            images[linker][fov] = per_fov
            print(f"  {linker} {fov}: max projections ready")
    return images


def run_cellpose(green, gray):
    img_2ch = np.stack([green, gray], axis=-1)
    model = cp_models.Cellpose(gpu=USE_GPU, model_type=CP_MODEL)
    masks, _, _, diams = model.eval(
        img_2ch,
        diameter=CP_DIAMETER,
        channels=[1, 2],
        flow_threshold=CP_FLOW_THRESH,
        cellprob_threshold=CP_CELLPROB,
    )
    return segmentation.relabel_sequential(masks)[0], diams


def run_watershed_fallback(green):
    from skimage.feature import peak_local_max
    from skimage.filters import gaussian, threshold_otsu
    from skimage.morphology import closing, disk, remove_small_objects
    from skimage.segmentation import watershed

    smoothed = gaussian(green.astype(float), sigma=2)
    positive = smoothed[smoothed > 0]
    threshold = threshold_otsu(positive) * 0.45 if positive.size else 0
    binary = closing(smoothed > threshold, disk(3))
    binary = remove_small_objects(binary, min_size=MIN_AREA_PX)
    distance = ndimage.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=8, labels=binary)
    markers = np.zeros(distance.shape, dtype=bool)
    if coords.size:
        markers[tuple(coords.T)] = True
    markers, _ = ndimage.label(markers)
    masks = watershed(-distance, markers, mask=binary)
    for prop in measure.regionprops(masks):
        if prop.area < MIN_AREA_PX or prop.area > MAX_AREA_PX:
            masks[masks == prop.label] = 0
    return segmentation.relabel_sequential(masks)[0]


def get_masks(linker, fov, images):
    cache = os.path.join(RESULTS_DIR, f"{linker}_{fov}_masks.npy")
    if os.path.exists(cache):
        return np.load(cache)
    if CELLPOSE_OK:
        print(f"    Running Cellpose for {linker} {fov}...")
        masks, diams = run_cellpose(images["pre_green"], images["pre_gray"])
        print(f"    {masks.max()} cells, diameter={diams:.1f}px")
    else:
        print("    Cellpose unavailable; using watershed fallback.")
        masks = run_watershed_fallback(images["pre_green"])
        print(f"    {masks.max()} cells from watershed fallback")
    np.save(cache, masks)
    return masks


def display_limits(img, low=0.5, high=99.5):
    positive = img[np.isfinite(img) & (img > 0)]
    if positive.size == 0:
        return 0, 1
    return np.percentile(positive, low), np.percentile(positive, high)


class QCViewer:
    def __init__(self, linker, fov, masks, images):
        self.linker = linker
        self.fov = fov
        self.masks = masks
        self.images = images
        self.excluded = set()
        self.history = []
        self._build()

    def _build(self):
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(24, 10), num=f"{self.linker} {self.fov} QC")
        self.fig.patch.set_facecolor("#0d1117")
        gs = gridspec.GridSpec(
            2, 4, figure=self.fig, left=0.02, right=0.98, top=0.92, bottom=0.10, wspace=0.04, hspace=0.08
        )
        self.ax_pre_g = self.fig.add_subplot(gs[0, 0])
        self.ax_post_g = self.fig.add_subplot(gs[1, 0])
        self.ax_pre_r = self.fig.add_subplot(gs[0, 1])
        self.ax_post_r = self.fig.add_subplot(gs[1, 1])
        self.ax_seg = self.fig.add_subplot(gs[:, 2])
        self.ax_zoom_g = self.fig.add_subplot(gs[0, 3])
        self.ax_zoom_r = self.fig.add_subplot(gs[1, 3])
        for ax in [self.ax_pre_g, self.ax_post_g, self.ax_pre_r, self.ax_post_r, self.ax_seg, self.ax_zoom_g, self.ax_zoom_r]:
            ax.axis("off")
            ax.set_facecolor("#0d1117")

        self.fig.text(0.5, 0.965, f"{self.linker} | {self.fov}", ha="center", va="top", fontsize=13, color="#e6edf3")
        self.fig.text(
            0.5,
            0.935,
            "Left-click a segmented cell to exclude/include. Right-click to zoom. Confirm when done.",
            ha="center",
            va="top",
            fontsize=9,
            color="#8b949e",
        )

        self.status_ax = self.fig.add_axes([0.02, 0.02, 0.43, 0.055])
        self.status_ax.axis("off")
        self.status = self.status_ax.text(0.02, 0.5, "", va="center", ha="left", fontsize=8.5, color="#79c0ff")

        ax_reset = self.fig.add_axes([0.50, 0.02, 0.12, 0.055])
        ax_undo = self.fig.add_axes([0.64, 0.02, 0.12, 0.055])
        ax_ok = self.fig.add_axes([0.78, 0.02, 0.14, 0.055])
        self.btn_reset = Button(ax_reset, "Reset", color="#21262d", hovercolor="#30363d")
        self.btn_undo = Button(ax_undo, "Undo", color="#21262d", hovercolor="#30363d")
        self.btn_ok = Button(ax_ok, "Confirm FOV", color="#238636", hovercolor="#2ea043")
        self.btn_reset.on_clicked(self._reset)
        self.btn_undo.on_clicked(self._undo)
        self.btn_ok.on_clicked(self._confirm)
        self.fig.canvas.mpl_connect("button_press_event", self._click)
        self._draw_all()

    def _imshow(self, ax, key, title, cmap):
        ax.clear()
        ax.axis("off")
        vmin, vmax = display_limits(self.images[key])
        ax.imshow(self.images[key], cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
        ax.set_title(title, color="#8b949e", fontsize=9)

    def _draw_all(self):
        self._imshow(self.ax_pre_g, "pre_green", "pre green", green_cmap)
        self._imshow(self.ax_post_g, "post_green", "post green", green_cmap)
        self._imshow(self.ax_pre_r, "pre_red", "pre red", red_cmap)
        self._imshow(self.ax_post_r, "post_red", "post red", red_cmap)
        self._draw_seg()
        self._update_status()

    def _draw_seg(self):
        self.ax_seg.clear()
        self.ax_seg.axis("off")
        vmin, vmax = display_limits(self.images["pre_green"])
        self.ax_seg.imshow(self.images["pre_green"], cmap=green_cmap, vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
        for prop in measure.regionprops(self.masks):
            lid = prop.label
            color = "#ff4444" if lid in self.excluded else "#00ffff"
            boundary = find_boundaries(self.masks == lid, mode="outer")
            rr, cc = np.where(boundary)
            self.ax_seg.scatter(cc, rr, c=color, s=0.3, linewidths=0, alpha=0.85)
            cy, cx = prop.centroid
            self.ax_seg.text(cx, cy, str(lid), color="#ffffff", fontsize=6, ha="center", va="center")
        self.ax_seg.set_title(f"segmentation | {self.masks.max()} cells | {len(self.excluded)} excluded", color="#8b949e", fontsize=9)
        self.fig.canvas.draw_idle()

    def _draw_zoom(self, label):
        if label == 0:
            return
        props = {prop.label: prop for prop in measure.regionprops(self.masks)}
        prop = props.get(label)
        if prop is None:
            return
        minr, minc, maxr, maxc = prop.bbox
        pad = 25
        r0, r1 = max(0, minr - pad), min(self.masks.shape[0], maxr + pad)
        c0, c1 = max(0, minc - pad), min(self.masks.shape[1], maxc + pad)
        crop_m = self.masks[r0:r1, c0:c1]
        for ax, key, cmap in [(self.ax_zoom_g, "pre_green", green_cmap), (self.ax_zoom_r, "post_red", red_cmap)]:
            ax.clear()
            ax.axis("off")
            crop = self.images[key][r0:r1, c0:c1]
            vmin, vmax = display_limits(crop)
            ax.imshow(crop, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
            rr, cc = np.where(find_boundaries(crop_m == label, mode="outer"))
            ax.scatter(cc, rr, c="#ff4444" if label in self.excluded else "#00ffff", s=0.5, linewidths=0)
            ax.set_title(f"cell {label} | {key}", color="#8b949e", fontsize=8)
        self.fig.canvas.draw_idle()

    def _click(self, event):
        if event.inaxes != self.ax_seg or event.xdata is None or event.ydata is None:
            return
        x, y = int(event.xdata + 0.5), int(event.ydata + 0.5)
        if not (0 <= y < self.masks.shape[0] and 0 <= x < self.masks.shape[1]):
            return
        label = int(self.masks[y, x])
        if label == 0:
            return
        if event.button == 1:
            self.history.append(frozenset(self.excluded))
            if label in self.excluded:
                self.excluded.remove(label)
            else:
                self.excluded.add(label)
            self._draw_seg()
            self._draw_zoom(label)
            self._update_status()
        elif event.button == 3:
            self._draw_zoom(label)

    def _update_status(self):
        ids = sorted(self.excluded)
        self.status.set_text(f"Cells: {self.masks.max()} | Excluded ({len(ids)}): {ids if ids else 'none'}")
        self.fig.canvas.draw_idle()

    def _undo(self, _event):
        if self.history:
            self.excluded = set(self.history.pop())
            self._draw_seg()
            self._update_status()

    def _reset(self, _event):
        self.history.append(frozenset(self.excluded))
        self.excluded.clear()
        self._draw_seg()
        self._update_status()

    def _confirm(self, _event):
        plt.close(self.fig)

    def run(self):
        plt.show(block=True)
        return self.excluded


def robust01(img):
    lo, hi = display_limits(img, 1, 99)
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)


def build_foreground_mask(images):
    from skimage.filters import gaussian, threshold_otsu
    from skimage.morphology import binary_closing, binary_opening, disk, remove_small_holes, remove_small_objects

    signal = np.maximum(robust01(images["pre_green"]), robust01(images["post_red"]))
    signal = gaussian(signal, sigma=FG_SMOOTH_SIGMA, preserve_range=True)
    positive = signal[np.isfinite(signal)]
    if positive.size == 0:
        mask = np.zeros(signal.shape, dtype=bool)
    else:
        try:
            threshold = threshold_otsu(positive)
        except ValueError:
            threshold = np.percentile(positive, 75)
        mask = signal > threshold

    mask = binary_opening(mask, disk(2))
    mask = binary_closing(mask, disk(4))
    mask = remove_small_holes(mask, area_threshold=FG_MIN_AREA_PX)
    mask = remove_small_objects(mask, min_size=FG_MIN_AREA_PX)

    if mask.mean() < 0.01:
        fallback = signal > np.percentile(signal, 80)
        mask = remove_small_objects(fallback, min_size=FG_MIN_AREA_PX)
    return mask.astype(bool), signal


def background_values_whole_fov(images, foreground):
    background = ~foreground
    fallback_used = False
    if background.sum() < max(100, 0.01 * background.size):
        fallback_used = True
        background = np.ones_like(foreground, dtype=bool)

    bg = {}
    for key in ("pre_green", "post_green", "pre_red", "post_red"):
        vals = images[key][background]
        if fallback_used:
            bg[key] = float(np.percentile(vals, BG_PERCENTILE))
        else:
            bg[key] = float(np.median(vals))
    return bg, background, fallback_used


def quantify_whole_fov(linker, fov, images):
    foreground, fg_signal = build_foreground_mask(images)
    bg, background, fallback_used = background_values_whole_fov(images, foreground)
    if foreground.sum() == 0:
        foreground = np.ones_like(background, dtype=bool)

    row = {
        "linker": linker,
        "condition": linker,
        "fov": fov,
        "n_foreground_px": int(foreground.sum()),
        "foreground_fraction": float(foreground.mean()),
        "background_px": int(background.sum()),
        "background_fallback_used": bool(fallback_used),
        "cell_id": 1,
    }
    for key in ("pre_green", "post_green", "pre_red", "post_red"):
        corrected = np.clip(images[key].astype(np.float32) - bg[key], 0, None)
        row[f"bg_{key}"] = bg[key]
        row[key] = float(corrected[foreground].mean())
        row[f"{key}_sum"] = float(corrected[foreground].sum())

    g_pre, g_post = row["pre_green"], row["post_green"]
    r_pre, r_post = row["pre_red"], row["post_red"]
    initial_total = max(g_pre + r_pre, 1e-9)
    post_total = max(g_post + r_post, 1e-9)
    row["green_decrease"] = (g_pre - g_post) / max(g_pre, 1e-9)
    row["green_decrease_abs"] = g_pre - g_post
    row["red_increase_initial_norm"] = (r_post - r_pre) / initial_total
    row["red_increase_abs"] = r_post - r_pre
    row["red_fold_change"] = r_post / max(r_pre, 1e-9)
    row["post_red_fraction"] = r_post / post_total
    row["conversion_balance"] = row["red_increase_initial_norm"] + row["green_decrease"]
    return row, foreground, background, fg_signal


def save_fov_qc_png(linker, fov, images, foreground, background, fg_signal, row):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor="white")
    axes = axes.ravel()
    panels = [
        ("pre_green", "pre green", green_cmap),
        ("post_green", "post green", green_cmap),
        ("pre_red", "pre red", red_cmap),
        ("post_red", "post red", red_cmap),
    ]
    for ax, (key, title, cmap) in zip(axes[:4], panels):
        vmin, vmax = display_limits(images[key])
        ax.imshow(images[key], cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(title)
        ax.axis("off")
    ax = axes[4]
    ax.imshow(fg_signal, cmap="magma", origin="upper")
    rr, cc = np.where(find_boundaries(foreground, mode="outer"))
    ax.scatter(cc, rr, c="#00ffff", s=0.25, linewidths=0)
    ax.set_title(f"foreground mask ({row['foreground_fraction']:.1%} of FOV)")
    ax.axis("off")
    ax = axes[5]
    bg_view = np.zeros((*foreground.shape, 3), dtype=np.float32)
    bg_view[foreground] = (0.0, 0.8, 0.8)
    bg_view[background] = (0.2, 0.2, 0.2)
    ax.imshow(bg_view, origin="upper")
    ax.set_title(f"background pixels ({row['background_px']})")
    ax.axis("off")
    fig.suptitle(
        f"{linker} {fov} QC | green decrease {row['green_decrease']:.3f} | red increase {row['red_increase_initial_norm']:.3f}",
        fontweight="bold",
    )
    fig.tight_layout()
    out = os.path.join(QC_DIR, f"{linker}_{fov}_qc.png")
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    return out


def process_lif(lif_path, list_series=False, skip_qc=False, force=False):
    lif, grouped = parse_lif(lif_path)
    if list_series:
        return []

    print("\nExtracting max projections...")
    images_by_linker = extract_tiffs(lif, grouped)

    all_records = []
    for linker in LINKERS:
        linker_records = []
        for fov in sorted(grouped.get(linker, {}), key=fov_sort_key):
            print(f"\nProcessing {linker} {fov}")
            images = images_by_linker[linker][fov]
            row, foreground, background, fg_signal = quantify_whole_fov(linker, fov, images)
            qc_png = save_fov_qc_png(linker, fov, images, foreground, background, fg_signal, row)
            linker_records.append(row)
            print(
                "    FOV quantified: "
                f"foreground={row['foreground_fraction']:.1%}, "
                f"green_decrease={row['green_decrease']:.3f}, "
                f"red_increase={row['red_increase_initial_norm']:.3f}. QC: {qc_png}"
            )

        if linker_records:
            out_csv = os.path.join(RESULTS_DIR, f"{linker}.csv")
            pd.DataFrame(linker_records).to_csv(out_csv, index=False)
            all_records.extend(linker_records)
            print(f"  Saved {len(linker_records)} FOVs to {out_csv}")

    return all_records


def rebuild_figures():
    csvs = [p for p in glob.glob(os.path.join(RESULTS_DIR, "*.csv")) if os.path.basename(p) not in {"all_cells.csv", "fov_summary.csv"}]
    if not csvs:
        print("No per-linker CSV files found in results/.")
        return
    df = pd.concat([pd.read_csv(path) for path in csvs], ignore_index=True)
    for linker, fov in EXCLUDED_FOVS:
        df = df[~((df["linker"] == linker) & (df["fov"] == fov))]
    df.to_csv(MASTER_CSV, index=False)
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
    fov_df.to_csv(os.path.join(RESULTS_DIR, "fov_summary.csv"), index=False)
    make_figures(df, fov_df, FIGURES_DIR)
    print(f"Master CSV: {MASTER_CSV}")


def main():
    parser = argparse.ArgumentParser(description="PHOCl-Cas9 linker photoconversion pipeline")
    parser.add_argument("--lif", nargs="+", default=["Project004.lif"], help="LIF file(s) to process")
    parser.add_argument("--list-series", action="store_true", help="Print inferred series structure and stop")
    parser.add_argument("--skip-qc", action="store_true", help="Deprecated; QC PNGs are always written without an interactive viewer")
    parser.add_argument("--force-qc", action="store_true", help="Deprecated; kept for compatibility with older commands")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate figures from existing CSVs")
    args = parser.parse_args()

    if args.figures_only:
        rebuild_figures()
        return

    for lif_path in args.lif:
        process_lif(
            lif_path,
            list_series=args.list_series,
            skip_qc=args.skip_qc,
            force=args.force_qc,
        )

    if not args.list_series:
        rebuild_figures()


if __name__ == "__main__":
    main()
