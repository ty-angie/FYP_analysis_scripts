"""
FACSx3 photoconversion leakage analysis from exported channel PNGs.

Segments miRFP703 from the magenta channel and tdTomato from the yellow
channel with Cellpose, then computes the leakage fraction per FOV as:

    tdTomato-associated miRFP703 masks / total miRFP703 masks

By default tdTomato association is measured after dilating each miRFP703 mask,
which is more appropriate when miRFP703 is nuclear and tdTomato is cytoplasmic.

Run from this folder, preferably in the existing Cellpose environment:

    conda activate cellpose223
    python facsx3_photoconversion_cellpose_overlap.py

Use --dry-run to only check which PNG pairs will be analysed.
"""

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from readlif.reader import LifFile
from scipy.stats import ttest_ind
from skimage.io import imread
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, binary_dilation, disk, remove_small_holes, remove_small_objects
from skimage.segmentation import expand_labels, find_boundaries


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_ROOT = ROOT / "FACSx3"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_ROOT / "cellpose_overlap_results_raw_lif"

GROUP_ORDER = ["c-_pre_pc", "c+_pre_pc", "c-_post_pc", "c+_post_pc"]
GROUP_LABELS = {
    "c-_pre_pc": "-cumate pre-PC",
    "c+_pre_pc": "+cumate pre-PC",
    "c-_post_pc": "-cumate post-PC",
    "c+_post_pc": "+cumate post-PC",
}
GROUP_TICK_LABELS = {
    "c-_pre_pc": "c- pre-PC",
    "c+_pre_pc": "c+ pre-PC",
    "c-_post_pc": "c- post-PC",
    "c+_post_pc": "c+ post-PC",
}
CONDITION_COLORS = {"TM": "#4A4A4A", "RER": "#4F8FD8"}

COMPARISONS = [
    ("Leakage from induction", "c-_pre_pc", "c+_pre_pc"),
    ("Light-induced activity", "c+_pre_pc", "c+_post_pc"),
    ("Light-only negative control", "c-_pre_pc", "c-_post_pc"),
    ("Final induced vs non-induced output", "c-_post_pc", "c+_post_pc"),
]

PNG_RE = re.compile(
    r"^(?P<date>\d{8})_FACSx3_reporter_photoconversion_repeat(?P<repeat>\d+)_"
    r"(?P<condition>RER|TM)_(?P<induction>c[+\-_])_"
    r"(?P<timepoint>pre_pc|post_pc(?:_2days)?)_"
    r"(?P<fov_tag>FOV|FPV)(?P<fov>\d+)_(?P<channel>magenta|yellow)\.png$"
)
LIF_SERIES_RE = re.compile(
    r"^(?P<condition>RER|TM)_(?P<induction>c[+-])_"
    r"(?P<timepoint>pre_pc|post_pc(?:_2days)?)/"
    r"(?P<fov_tag>FOV|FPV)(?P<fov>\d+)$"
)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def normalize_timepoint(value):
    if value.startswith("post_pc"):
        return "post_pc"
    return "pre_pc"


def normalize_induction(value):
    if value == "c_":
        return "c+"
    return value


def read_channel_png(path):
    image = imread(path)
    if image.ndim == 3:
        image = image[..., :3].max(axis=2)
    return image.astype(np.float32)


def max_project_lif_channel(lif_image, channel_index):
    stack = [
        np.asarray(lif_image.get_frame(z=z, t=0, c=channel_index))
        for z in range(lif_image.nz)
    ]
    return np.max(np.stack(stack, axis=0), axis=0).astype(np.float32)


def robust_rescale(image, lower=1, upper=99.8):
    lo, hi = np.percentile(image, [lower, upper])
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0, 1).astype(np.float32)


def remove_small_masks(masks, min_area):
    cleaned = np.zeros_like(masks, dtype=np.int32)
    next_label = 1
    for region in regionprops(masks):
        if region.area < min_area:
            continue
        cleaned[masks == region.label] = next_label
        next_label += 1
    return cleaned


def relabel_kept_masks(masks, keep_labels):
    cleaned = np.zeros_like(masks, dtype=np.int32)
    next_label = 1
    for label in keep_labels:
        cleaned[masks == label] = next_label
        next_label += 1
    return cleaned


def dilated_mask_pixels(mask_pixels, radius_px):
    if radius_px <= 0:
        return mask_pixels
    return binary_dilation(mask_pixels, footprint=disk(radius_px))


def filter_tdtomato_masks(masks, image, mirfp_masks, args):
    keep = []
    ref_pixels = expand_labels(mirfp_masks, distance=args.association_radius_px) > 0
    min_mean = np.percentile(image, args.tdtomato_min_mean_percentile)
    min_max = np.percentile(image, args.tdtomato_min_max_percentile)
    rows = []

    for region in regionprops(masks, intensity_image=image):
        label = int(region.label)
        pixels = masks == label
        area = int(region.area)
        ref_overlap = int(np.sum(pixels & ref_pixels))
        ref_overlap_fraction = ref_overlap / area if area else 0.0
        max_intensity = float(image[pixels].max()) if area else np.nan

        reasons = []
        if area < args.min_mask_area_tdtomato:
            reasons.append("area_below_min")
        if area > args.tdtomato_max_area:
            reasons.append("area_above_max")
        if region.solidity < args.tdtomato_min_solidity:
            reasons.append("solidity_below_min")
        if region.eccentricity > args.tdtomato_max_eccentricity:
            reasons.append("eccentricity_above_max")
        if region.mean_intensity < min_mean:
            reasons.append("mean_intensity_below_percentile")
        if max_intensity < min_max:
            reasons.append("max_intensity_below_percentile")
        if ref_overlap < args.tdtomato_min_reference_overlap_pixels:
            reasons.append("reference_overlap_pixels_below_min")
        if ref_overlap_fraction < args.tdtomato_min_reference_overlap_fraction:
            reasons.append("reference_overlap_fraction_below_min")

        if not reasons:
            keep.append(label)

        rows.append({
            "Original_Label": label,
            "Area_px": area,
            "Mean_Intensity": float(region.mean_intensity),
            "Max_Intensity": max_intensity,
            "Solidity": float(region.solidity),
            "Eccentricity": float(region.eccentricity),
            "Reference_Overlap_Pixels": ref_overlap,
            "Reference_Overlap_Fraction": ref_overlap_fraction,
            "Kept": not reasons,
            "Filter_Reasons": ";".join(reasons),
        })

    return relabel_kept_masks(masks, keep), pd.DataFrame(rows)


def segment_tdtomato_threshold(image, args):
    """Segment sparse tdTomato signal as thresholded connected components."""
    smooth = gaussian(image.astype(np.float32), sigma=args.tdtomato_threshold_sigma, preserve_range=True)
    if args.tdtomato_threshold_method == "otsu":
        threshold = float(threshold_otsu(smooth))
    elif args.tdtomato_threshold_method == "max_percentile_otsu":
        threshold = max(
            float(np.percentile(smooth, args.tdtomato_threshold_percentile)),
            float(threshold_otsu(smooth)),
        )
    else:
        threshold = float(np.percentile(smooth, args.tdtomato_threshold_percentile))

    binary = smooth > threshold
    binary = remove_small_objects(binary, min_size=args.min_mask_area_tdtomato)
    if args.tdtomato_threshold_closing_radius > 0:
        binary = binary_closing(binary, footprint=disk(args.tdtomato_threshold_closing_radius))
    if args.tdtomato_threshold_hole_area > 0:
        binary = remove_small_holes(binary, area_threshold=args.tdtomato_threshold_hole_area)

    masks = label(binary).astype(np.int32)
    return remove_small_masks(masks, args.min_mask_area_tdtomato), threshold


def make_qc_edge_overlay(mirfp_img, tdtomato_img, mirfp_masks, tdtomato_masks, association_radius_px, out_path):
    """
    Save separate QC panels for tdTomato and miRFP channels.

    Outputs (derived from out_path, e.g. …/qc_montages/{stem}_segmentation_edges.png):
      {stem}_tdtomato_qc.png   — greyscale tdTomato raw + gold segmentation edges
      {stem}_mirfp_qc.png      — greyscale miRFP703 raw + cyan edges + green association zone
      {stem}_segmentation_edges.png  — original merged 2-panel montage (kept for compatibility)
    """
    out_path = Path(out_path)
    stem_base = out_path.stem.replace("_segmentation_edges", "")
    td_out  = out_path.parent / f"{stem_base}_tdtomato_qc.png"
    mir_out = out_path.parent / f"{stem_base}_mirfp_qc.png"

    mirfp_r = robust_rescale(mirfp_img)
    tdt_r   = robust_rescale(tdtomato_img)

    mirfp_edges      = find_boundaries(mirfp_masks, mode="outer")
    association_edges = find_boundaries(expand_labels(mirfp_masks, distance=association_radius_px) > 0, mode="outer")
    tdt_edges = find_boundaries(tdtomato_masks, mode="outer")

    # ---- tdTomato panel: greyscale background + gold edges ----
    td_panel = np.stack([tdt_r] * 3, axis=-1)
    td_panel[tdt_edges] = [1.0, 0.80, 0.0]   # gold

    # ---- miRFP panel: greyscale background + cyan edges + green association zone ----
    mir_panel = np.stack([mirfp_r] * 3, axis=-1)
    mir_panel[association_edges] = [0.15, 1.0, 0.25]   # green
    mir_panel[mirfp_edges]       = [0.0,  0.95, 1.0]   # cyan

    for panel, path, title in [
        (td_panel,  td_out,  "tdTomato  |  gold = segmented masks"),
        (mir_panel, mir_out, "miRFP703  |  cyan = masks, green = association zone"),
    ]:
        fig, ax = plt.subplots(figsize=(5.0, 4.5))
        ax.imshow(panel)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.tight_layout(pad=0.3)
        fig.savefig(path, dpi=180)
        plt.close(fig)

    # ---- Keep the legacy merged montage so old review CSVs still work ----
    merged = np.zeros((*mirfp_r.shape, 3), dtype=np.float32)
    merged[..., 0] = np.maximum(mirfp_r * 0.85, tdt_r * 0.95)
    merged[..., 1] = tdt_r * 0.95
    merged[..., 2] = mirfp_r * 0.85
    overlay = merged.copy()
    overlay[association_edges] = [0.15, 1.0, 0.25]
    overlay[mirfp_edges]       = [0.0, 0.95, 1.0]
    overlay[tdt_edges]         = [1.0, 0.80, 0.0]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7))
    axes[0].imshow(merged);  axes[0].set_title("merged channels", fontsize=10)
    axes[1].imshow(overlay); axes[1].set_title("cyan=miRFP, green=assoc zone, gold=tdTomato", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def segment_single_channel(model, image, diameter, min_area, cellprob_threshold, flow_threshold, normalize):
    result = model.eval(
        image,
        channels=[0, 0],
        diameter=diameter,
        cellprob_threshold=cellprob_threshold,
        flow_threshold=flow_threshold,
        normalize=normalize,
    )
    masks = result[0] if isinstance(result, tuple) else result
    return remove_small_masks(masks.astype(np.int32), min_area)


def discover_png_pairs(input_root):
    rows = []
    for path in Path(input_root).rglob("*.png"):
        match = PNG_RE.match(path.name)
        if not match:
            continue
        info = match.groupdict()
        timepoint = normalize_timepoint(info["timepoint"])
        induction = normalize_induction(info["induction"])
        rows.append({
            "repeat": f"repeat{info['repeat']}",
            "date": info["date"],
            "condition": info["condition"],
            "induction": induction,
            "timepoint": timepoint,
            "group": f"{induction}_{timepoint}",
            "fov": int(info["fov"]),
            "fov_tag": info["fov_tag"],
            "channel": info["channel"],
            "path": str(path),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No matching magenta/yellow PNGs found under {input_root}")

    pairs = (
        df.pivot_table(
            index=["repeat", "date", "condition", "induction", "timepoint", "group", "fov"],
            columns="channel",
            values="path",
            aggfunc="first",
        )
        .reset_index()
    )
    pairs.columns.name = None
    missing = pairs[pairs[["magenta", "yellow"]].isna().any(axis=1)]
    if not missing.empty:
        raise RuntimeError(
            "Some FOVs are missing magenta/yellow pairs:\n"
            + missing.to_string(index=False)
        )

    return pairs.sort_values(["repeat", "condition", "group", "fov"]).reset_index(drop=True)


def discover_lif_series(input_root):
    rows = []
    for lif_path in Path(input_root).rglob("*.lif"):
        repeat_match = re.search(r"repeat(?P<repeat>\d+)", lif_path.stem)
        date_match = re.search(r"(?P<date>\d{8})", lif_path.stem)
        repeat = f"repeat{repeat_match.group('repeat')}" if repeat_match else lif_path.stem
        date = date_match.group("date") if date_match else ""
        for lif_image in LifFile(str(lif_path)).get_iter_image():
            match = LIF_SERIES_RE.match(lif_image.name)
            if not match:
                continue
            info = match.groupdict()
            timepoint = normalize_timepoint(info["timepoint"])
            induction = normalize_induction(info["induction"])
            rows.append({
                "repeat": repeat,
                "date": date,
                "condition": info["condition"],
                "induction": induction,
                "timepoint": timepoint,
                "group": f"{induction}_{timepoint}",
                "fov": int(info["fov"]),
                "fov_tag": info["fov_tag"],
                "lif_path": str(lif_path),
                "lif_series": lif_image.name,
                "z_slices": lif_image.nz,
                "channels": lif_image.channels,
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No matching LIF series found under {input_root}")
    return df.sort_values(["repeat", "condition", "group", "fov"]).reset_index(drop=True)


def measure_per_cell(mirfp_masks, tdtomato_masks, mirfp_img, tdtomato_img, meta, args):
    rows = []
    tdtomato_pixels = tdtomato_masks > 0
    expanded_mirfp_labels = expand_labels(mirfp_masks, distance=args.association_radius_px)
    mirfp_bg = float(np.percentile(mirfp_img, 5))
    tdt_bg = float(np.percentile(tdtomato_img, 5))

    for region in regionprops(mirfp_masks):
        cell_pixels = mirfp_masks == region.label
        association_pixels = expanded_mirfp_labels == region.label
        area = int(region.area)
        association_area = int(np.sum(association_pixels))
        direct_overlap_pixels = int(np.sum(cell_pixels & tdtomato_pixels))
        direct_overlap_fraction = direct_overlap_pixels / area if area else np.nan
        associated_pixels = int(np.sum(association_pixels & tdtomato_pixels))
        associated_fraction_of_nuclear_area = associated_pixels / area if area else np.nan
        associated_fraction_of_association_area = (
            associated_pixels / association_area if association_area else np.nan
        )
        associated_tdtomato_labels = np.unique(tdtomato_masks[association_pixels & tdtomato_pixels])
        associated_tdtomato_labels = [int(label) for label in associated_tdtomato_labels if label > 0]
        is_positive = (
            associated_fraction_of_nuclear_area >= args.association_fraction_threshold
            and associated_pixels >= args.min_association_pixels
        )
        mirfp_sum = float(np.clip(mirfp_img[cell_pixels] - mirfp_bg, 0, None).sum())
        tdt_sum = float(np.clip(tdtomato_img[association_pixels] - tdt_bg, 0, None).sum())

        row = dict(meta)
        row.update({
            "miRFP_Label": int(region.label),
            "miRFP_Area_px": area,
            "Association_Radius_px": args.association_radius_px,
            "Association_Area_px": association_area,
            "Direct_Overlap_Pixels": direct_overlap_pixels,
            "Direct_Overlap_Fraction": direct_overlap_fraction,
            "Associated_tdTomato_Pixels": associated_pixels,
            "Associated_tdTomato_Fraction_of_miRFP_Area": associated_fraction_of_nuclear_area,
            "Associated_tdTomato_Fraction_of_Association_Area": associated_fraction_of_association_area,
            "Associated_tdTomato_Label_Count": len(associated_tdtomato_labels),
            "Associated_tdTomato_Labels": ";".join(map(str, associated_tdtomato_labels)),
            "tdTomato_Positive_By_Association": bool(is_positive),
            "tdTomato_Positive_By_Overlap": bool(
                direct_overlap_fraction >= args.overlap_fraction_threshold
                and direct_overlap_pixels >= args.min_overlap_pixels
            ),
            "tdTomato_to_miRFP_Intensity_Ratio": tdt_sum / mirfp_sum if mirfp_sum > 0 else np.nan,
        })
        rows.append(row)

    return pd.DataFrame(rows)


def significance_label(p_value):
    if pd.isna(p_value):
        return "n/a"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def run_ttests(per_fov, equal_var=False):
    rows = []
    for repeat in sorted(per_fov["repeat"].unique()):
        for condition in ["TM", "RER"]:
            subset = per_fov[(per_fov["repeat"] == repeat) & (per_fov["condition"] == condition)]
            for question, group_a, group_b in COMPARISONS:
                a = subset.loc[subset["group"] == group_a, "Leakage_Fraction"].dropna().values
                b = subset.loc[subset["group"] == group_b, "Leakage_Fraction"].dropna().values
                if len(a) < 2 or len(b) < 2:
                    stat = np.nan
                    p_value = np.nan
                else:
                    result = ttest_ind(a, b, equal_var=equal_var, nan_policy="omit")
                    stat = float(result.statistic)
                    p_value = float(result.pvalue)
                rows.append({
                    "repeat": repeat,
                    "condition": condition,
                    "Question": question,
                    "Group_A": GROUP_LABELS[group_a],
                    "Group_B": GROUP_LABELS[group_b],
                    "N_A": len(a),
                    "N_B": len(b),
                    "Mean_A": float(np.mean(a)) if len(a) else np.nan,
                    "Mean_B": float(np.mean(b)) if len(b) else np.nan,
                    "SD_A": float(np.std(a, ddof=1)) if len(a) > 1 else np.nan,
                    "SD_B": float(np.std(b, ddof=1)) if len(b) > 1 else np.nan,
                    "Test": "unpaired t-test" if equal_var else "Welch unpaired t-test",
                    "t_statistic": stat,
                    "p_value": p_value,
                    "Significance": significance_label(p_value),
                })
    return pd.DataFrame(rows)


def _parse_excluded_ids(raw):
    """Parse semicolon-separated cell label IDs from the reviewer CSV."""
    if pd.isna(raw) or str(raw).strip() in ("", "nan"):
        return set()
    return {int(x) for x in str(raw).split(";") if x.strip().isdigit()}


def apply_cell_exclusions(tdtomato_masks, excluded_ids):
    """
    Zero out specific cell labels in a tdTomato mask array.

    Parameters
    ----------
    tdtomato_masks : np.ndarray  (int32)
    excluded_ids   : set of int  — label IDs to remove (from reviewer CSV)

    Returns
    -------
    np.ndarray with excluded labels set to 0, remaining labels re-packed 1..N.
    """
    if not excluded_ids:
        return tdtomato_masks
    cleaned = tdtomato_masks.copy()
    for cell_id in excluded_ids:
        cleaned[cleaned == cell_id] = 0
    # Re-pack labels so they remain 1..N contiguous
    return remove_small_masks(cleaned, min_area=0)


def apply_manual_qc(per_fov, review_csv, include_uncertain=True):
    df = per_fov.copy()
    df["tdTomato_QC"] = ""
    df["tdTomato_Excluded_IDs"] = ""
    df["Manual_QC_Included"] = True
    if not review_csv:
        return df

    review_path = Path(review_csv)
    if not review_path.exists():
        print(f"Manual QC file not found, skipping QC filter: {review_path}", flush=True)
        return df

    review = pd.read_csv(review_path)
    key_cols = ["repeat", "condition", "group", "fov"]
    keep_cols = key_cols + ["tdTomato_QC", "tdTomato_Excluded_IDs"]
    missing_cols = [col for col in ["repeat", "condition", "group", "fov", "tdTomato_QC"]
                    if col not in review.columns]
    if missing_cols:
        raise RuntimeError(f"Manual QC file is missing columns: {missing_cols}")

    review = review[[c for c in keep_cols if c in review.columns]].copy()
    drop_cols = [c for c in ["tdTomato_QC", "tdTomato_Excluded_IDs", "Manual_QC_Included"]
                 if c in df.columns]
    df = df.drop(columns=drop_cols).merge(review, on=key_cols, how="left")
    df["tdTomato_QC"] = df["tdTomato_QC"].fillna("")
    df["tdTomato_Excluded_IDs"] = df.get("tdTomato_Excluded_IDs", pd.Series("", index=df.index)).fillna("")
    statuses = df["tdTomato_QC"].str.lower()
    df["Manual_QC_Included"] = statuses.ne("fail")
    if not include_uncertain:
        df["Manual_QC_Included"] &= statuses.ne("uncertain")
    return df


def summarize_per_fov(per_fov):
    return (
        per_fov.groupby(["repeat", "condition", "group"], as_index=False)
        .agg(
            Mean_Leakage_Fraction=("Leakage_Fraction", "mean"),
            SD_Leakage_Fraction=("Leakage_Fraction", "std"),
            N_FOVs=("Leakage_Fraction", "size"),
            Mean_miRFP_masks=("N_miRFP_masks", "mean"),
        )
    )


def add_sig_bar(ax, x1, x2, y, h, label):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", lw=1.5)
    ax.text((x1 + x2) / 2, y + h, label, ha="center", va="bottom", fontsize=11, fontweight="bold")


def plot_repeat(per_fov, stats_df, repeat, output_dir):
    plot_df = per_fov[per_fov["repeat"] == repeat].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6), sharey=True)
    y_max = max(0.12, plot_df["Leakage_Fraction"].max() * 1.75)

    for ax, condition in zip(axes, ["TM", "RER"]):
        cond_df = plot_df[plot_df["condition"] == condition]
        color = CONDITION_COLORS[condition]
        x_positions = np.arange(len(GROUP_ORDER))

        for i, group in enumerate(GROUP_ORDER):
            values = cond_df.loc[cond_df["group"] == group, "Leakage_Fraction"].dropna().values
            rng = np.random.default_rng(1000 + i)
            jitter = rng.uniform(-0.10, 0.10, size=len(values))
            ax.scatter(
                np.full(len(values), i) + jitter,
                values,
                s=42,
                color=color,
                alpha=0.78,
                edgecolor="none",
                zorder=3,
                label=condition if i == 0 else None,
            )
            if len(values):
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                ax.errorbar(
                    i,
                    mean,
                    yerr=sd,
                    fmt="_",
                    markersize=26,
                    markeredgewidth=2.4,
                    color=color,
                    ecolor=color,
                    elinewidth=2.0,
                    capsize=8,
                    capthick=2.0,
                    zorder=4,
                )

        ax.set_ylim(0, y_max)
        stat_subset = stats_df[(stats_df["repeat"] == repeat) & (stats_df["condition"] == condition)]
        bar_specs = [
            ("Leakage from induction", 0, 1, 0.74),
            ("Light-induced activity", 1, 3, 0.86),
            ("Light-only negative control", 0, 2, 0.62),
            ("Final induced vs non-induced output", 2, 3, 0.50),
        ]
        for question, x1, x2, y_frac in bar_specs:
            row = stat_subset[stat_subset["Question"] == question]
            label = row.iloc[0]["Significance"] if not row.empty else "n/a"
            add_sig_bar(ax, x1, x2, y_max * y_frac, y_max * 0.035, label)

        ax.set_title(condition, fontsize=16, fontweight="bold")
        ax.set_xticks(x_positions)
        ax.set_xticklabels([GROUP_TICK_LABELS[g] for g in GROUP_ORDER], rotation=18, ha="right")
        ax.grid(axis="y", alpha=0.28, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(1.3)

    axes[0].set_ylabel("tdTomato+ fraction among miRFP703+ cells", fontsize=12, fontweight="bold")
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=CONDITION_COLORS["TM"], markersize=8, label="TM"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=CONDITION_COLORS["RER"], markersize=8, label="RER"),
        plt.Line2D([0], [0], color="#333333", lw=2, marker="_", markersize=14, label="mean +/- SD"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(0.985, 0.95))
    fig.suptitle(f"FACSx3 photoconversion reporter leakage: {repeat}", fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.86, bottom=0.18, top=0.82, wspace=0.20)

    prefix = output_dir / "figures" / f"{repeat}_TM_RER_photoconversion_overlap_dotplot"
    fig.savefig(f"{prefix}.png", dpi=300)
    fig.savefig(f"{prefix}.pdf")
    plt.close(fig)


def run_analysis(args):
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "raw_projections")
    ensure_dir(output_dir / "masks")
    ensure_dir(output_dir / "qc_montages")
    ensure_dir(output_dir / "figures")

    if args.input_source == "lif":
        pairs = discover_lif_series(args.input_root)
        manifest_name = "lif_series_manifest.csv"
    else:
        pairs = discover_png_pairs(args.input_root)
        manifest_name = "png_pair_manifest.csv"
    pairs.to_csv(output_dir / manifest_name, index=False)
    if args.dry_run:
        print(pairs.groupby(["repeat", "condition", "group"]).size().to_string())
        print(f"\nDry run only. Manifest saved to: {output_dir / manifest_name}")
        return
    if args.plot_only:
        base_per_fov_path = output_dir / "per_fov_leakage.csv"
        if not base_per_fov_path.exists():
            raise RuntimeError(f"--plot-only requires {base_per_fov_path.name} in the output folder.")
        per_fov = pd.read_csv(base_per_fov_path)
        if args.use_manual_qc:
            per_fov_qc = apply_manual_qc(per_fov, args.manual_qc_csv, include_uncertain=args.include_uncertain_qc)
            per_fov_qc.to_csv(output_dir / "per_fov_leakage_with_manual_qc.csv", index=False)
            per_fov = per_fov_qc[per_fov_qc["Manual_QC_Included"]].copy()
            per_fov.to_csv(output_dir / "per_fov_leakage_manual_qc_filtered.csv", index=False)
            summarize_per_fov(per_fov).to_csv(output_dir / "summary_leakage_manual_qc_filtered.csv", index=False)
            stats_df = run_ttests(per_fov, equal_var=args.equal_var)
            stats_df.to_csv(output_dir / "unpaired_ttests_manual_qc_filtered.csv", index=False)
        else:
            stats_path = output_dir / "unpaired_ttests.csv"
            if stats_path.exists():
                stats_df = pd.read_csv(stats_path)
            else:
                stats_df = run_ttests(per_fov, equal_var=args.equal_var)
                stats_df.to_csv(stats_path, index=False)
        for repeat in sorted(per_fov["repeat"].unique()):
            plot_repeat(per_fov, stats_df, repeat, output_dir)
        print(f"Regenerated figures in: {output_dir / 'figures'}")
        return

    if args.recompute_from_existing or args.resegment_tdtomato_from_existing:
        model = None
        if args.resegment_tdtomato_from_existing:
            print("Re-segmenting tdTomato from existing projections, then recomputing metrics.", flush=True)
        else:
            print("Recomputing metrics from existing projections and masks.", flush=True)
    else:
        from cellpose import models
        print(f"Loading Cellpose model={args.model_type}, gpu={args.gpu}", flush=True)
        model = models.CellposeModel(gpu=args.gpu, model_type=args.model_type)

    per_cell_tables = []
    per_fov_rows = []
    filter_tables = []
    lif_cache = {}

    # Pre-load cell-level exclusions from reviewer CSV (keyed by FOV stem)
    cell_exclusions = {}   # stem -> set of int label IDs
    _review_path = Path(args.manual_qc_csv)
    if args.use_manual_qc and _review_path.exists():
        _rev = pd.read_csv(_review_path)
        if "tdTomato_Excluded_IDs" in _rev.columns:
            for _, _r in _rev.iterrows():
                _stem = f"{_r['repeat']}_{_r['condition']}_{_r['group']}_FOV{int(_r['fov'])}"
                _ids  = _parse_excluded_ids(_r.get("tdTomato_Excluded_IDs", ""))
                if _ids:
                    cell_exclusions[_stem] = _ids
            if cell_exclusions:
                print(f"  Cell-level exclusions loaded for {len(cell_exclusions)} FOVs.", flush=True)

    for _, row in pairs.iterrows():
        meta = row.to_dict()
        base = f"{meta['repeat']}_{meta['condition']}_{meta['group']}_FOV{meta['fov']}"
        tdtomato_threshold = np.nan
        print(f"[RUN] {base}", flush=True)

        mirfp_projection_path = output_dir / "raw_projections" / f"{base}_miRFP703_maxproj.tif"
        tdtomato_projection_path = output_dir / "raw_projections" / f"{base}_tdTomato_maxproj.tif"
        if (args.recompute_from_existing or args.resegment_tdtomato_from_existing) and mirfp_projection_path.exists() and tdtomato_projection_path.exists():
            mirfp_img = tifffile.imread(mirfp_projection_path).astype(np.float32)
            tdtomato_img = tifffile.imread(tdtomato_projection_path).astype(np.float32)
        elif args.input_source == "lif":
            lif_path = meta["lif_path"]
            if lif_path not in lif_cache:
                lif_cache[lif_path] = {
                    lif_image.name: lif_image
                    for lif_image in LifFile(str(lif_path)).get_iter_image()
                }
            lif_image = lif_cache[lif_path][meta["lif_series"]]
            mirfp_img = max_project_lif_channel(lif_image, args.mirfp_channel)
            tdtomato_img = max_project_lif_channel(lif_image, args.tdtomato_channel)
            tifffile.imwrite(mirfp_projection_path, mirfp_img)
            tifffile.imwrite(tdtomato_projection_path, tdtomato_img)
        else:
            mirfp_img = read_channel_png(meta["magenta"])
            tdtomato_img = read_channel_png(meta["yellow"])

        mirfp_mask_path = output_dir / "masks" / f"{base}_miRFP_masks.tif"
        tdtomato_mask_path = output_dir / "masks" / f"{base}_tdTomato_masks.tif"
        if args.recompute_from_existing or args.resegment_tdtomato_from_existing:
            if not mirfp_mask_path.exists() or (args.recompute_from_existing and not tdtomato_mask_path.exists()):
                raise RuntimeError(f"Missing existing masks for {base}")
            mirfp_masks = tifffile.imread(mirfp_mask_path).astype(np.int32)
            if args.resegment_tdtomato_from_existing:
                tdtomato_masks_raw, tdtomato_threshold = segment_tdtomato_threshold(tdtomato_img, args)
                tdtomato_masks, filter_df = filter_tdtomato_masks(tdtomato_masks_raw, tdtomato_img, mirfp_masks, args)
                tifffile.imwrite(tdtomato_mask_path, tdtomato_masks.astype(np.uint16))
            else:
                tdtomato_masks = tifffile.imread(tdtomato_mask_path).astype(np.int32)
                tdtomato_masks_raw = tdtomato_masks
                filter_df = pd.DataFrame()
        else:
            mirfp_masks = segment_single_channel(
                model,
                mirfp_img,
                args.mirfp_diameter,
                args.min_mask_area_mirfp,
                args.mirfp_cellprob_threshold,
                args.flow_threshold,
                args.normalize,
            )
            if args.tdtomato_segmentation == "threshold":
                tdtomato_masks_raw, tdtomato_threshold = segment_tdtomato_threshold(tdtomato_img, args)
            else:
                tdtomato_masks_raw = segment_single_channel(
                    model,
                    tdtomato_img,
                    args.tdtomato_diameter,
                    args.min_mask_area_tdtomato,
                    args.tdtomato_cellprob_threshold,
                    args.flow_threshold,
                    args.normalize,
                )
                tdtomato_threshold = np.nan
            tdtomato_masks, filter_df = filter_tdtomato_masks(tdtomato_masks_raw, tdtomato_img, mirfp_masks, args)
            tifffile.imwrite(mirfp_mask_path, mirfp_masks.astype(np.uint16))
            tifffile.imwrite(tdtomato_mask_path, tdtomato_masks.astype(np.uint16))

        # Apply per-cell exclusions from manual QC reviewer (false positive removal)
        _excl = cell_exclusions.get(base, set())
        if _excl:
            n_before = int(tdtomato_masks.max())
            tdtomato_masks = apply_cell_exclusions(tdtomato_masks, _excl)
            n_after = int(tdtomato_masks.max())
            print(f"  Applied {len(_excl)} cell exclusion(s): tdTomato masks {n_before} → {n_after}", flush=True)

        make_qc_edge_overlay(
            mirfp_img,
            tdtomato_img,
            mirfp_masks,
            tdtomato_masks,
            args.association_radius_px,
            output_dir / "qc_montages" / f"{base}_segmentation_edges.png",
        )

        cell_df = measure_per_cell(mirfp_masks, tdtomato_masks, mirfp_img, tdtomato_img, meta, args)
        per_cell_tables.append(cell_df)

        if not filter_df.empty:
            for key in ["repeat", "date", "condition", "induction", "timepoint", "group", "fov"]:
                filter_df[key] = meta[key]
            filter_df["tdTomato_Segmentation_Method"] = args.tdtomato_segmentation
            filter_df["tdTomato_Threshold"] = tdtomato_threshold if "tdtomato_threshold" in locals() else np.nan
            filter_tables.append(filter_df)

        n_mirfp = len(cell_df)
        n_tdt_pos = int(cell_df["tdTomato_Positive_By_Association"].sum()) if n_mirfp else 0
        n_tdt_pos_direct_overlap = int(cell_df["tdTomato_Positive_By_Overlap"].sum()) if n_mirfp else 0
        per_fov_rows.append({
            **{key: meta[key] for key in ["repeat", "date", "condition", "induction", "timepoint", "group", "fov"]},
            "N_miRFP_masks": n_mirfp,
            "N_tdTomato_masks_raw": int(tdtomato_masks_raw.max()),
            "N_tdTomato_masks_after_filter": int(tdtomato_masks.max()),
            "tdTomato_Segmentation_Method": args.tdtomato_segmentation,
            "tdTomato_Threshold": tdtomato_threshold if "tdtomato_threshold" in locals() else np.nan,
            "tdTomato_Positive_Count": n_tdt_pos,
            "tdTomato_Positive_Count_Direct_Overlap": n_tdt_pos_direct_overlap,
            "Leakage_Fraction": n_tdt_pos / n_mirfp if n_mirfp else np.nan,
            "Direct_Overlap_Fraction": n_tdt_pos_direct_overlap / n_mirfp if n_mirfp else np.nan,
            "Association_Radius_px": args.association_radius_px,
            "Association_Method": "dilated_miRFP703_neighborhood",
            "Mean_Associated_tdTomato_Fraction_of_miRFP_Area": (
                cell_df["Associated_tdTomato_Fraction_of_miRFP_Area"].mean() if n_mirfp else np.nan
            ),
            "Mean_Direct_Overlap_Fraction": cell_df["Direct_Overlap_Fraction"].mean() if n_mirfp else np.nan,
            "Mean_tdTomato_to_miRFP_Intensity_Ratio": cell_df["tdTomato_to_miRFP_Intensity_Ratio"].mean() if n_mirfp else np.nan,
            "input_source": args.input_source,
            "miRFP703_channel_index": args.mirfp_channel if args.input_source == "lif" else np.nan,
            "tdTomato_channel_index": args.tdtomato_channel if args.input_source == "lif" else np.nan,
            "lif_path": meta.get("lif_path", ""),
            "lif_series": meta.get("lif_series", ""),
            "magenta_path": meta.get("magenta", ""),
            "yellow_path": meta.get("yellow", ""),
        })

    per_cell = pd.concat(per_cell_tables, ignore_index=True) if per_cell_tables else pd.DataFrame()
    per_fov = pd.DataFrame(per_fov_rows)
    per_fov_qc = apply_manual_qc(per_fov, args.manual_qc_csv, include_uncertain=args.include_uncertain_qc)
    per_fov_for_stats = (
        per_fov_qc[per_fov_qc["Manual_QC_Included"]].copy()
        if args.use_manual_qc
        else per_fov.copy()
    )
    summary = summarize_per_fov(per_fov_for_stats)
    stats_df = run_ttests(per_fov, equal_var=args.equal_var)
    stats_for_plot = run_ttests(per_fov_for_stats, equal_var=args.equal_var)
    method = pd.DataFrame([{
        "input_root": str(Path(args.input_root).resolve()),
        "input_source": args.input_source,
        "output_dir": str(output_dir.resolve()),
        "source_channels": (
            f"LIF raw max projection: miRFP703 channel {args.mirfp_channel}, tdTomato channel {args.tdtomato_channel}"
            if args.input_source == "lif"
            else "PNG max projection: magenta=miRFP703, yellow=tdTomato"
        ),
        "Cellpose_Model": args.model_type,
        "Cellpose_GPU": args.gpu,
        "miRFP_Diameter": args.mirfp_diameter,
        "tdTomato_Segmentation_Method": args.tdtomato_segmentation,
        "tdTomato_Threshold_Method": args.tdtomato_threshold_method,
        "tdTomato_Threshold_Percentile": args.tdtomato_threshold_percentile,
        "tdTomato_Diameter": args.tdtomato_diameter,
        "Association_Method": "dilated_miRFP703_neighborhood",
        "Association_Radius_px": args.association_radius_px,
        "Association_Fraction_Threshold": args.association_fraction_threshold,
        "Min_Association_Pixels": args.min_association_pixels,
        "Overlap_Fraction_Threshold": args.overlap_fraction_threshold,
        "Min_Overlap_Pixels": args.min_overlap_pixels,
        "Reporter_Positive_Definition": "tdTomato mask intersects a dilated miRFP703 mask neighborhood above threshold",
        "T_Test": "unpaired t-test" if args.equal_var else "Welch unpaired t-test",
    }])

    per_cell.to_csv(output_dir / "per_cell_overlap_measurements.csv", index=False)
    per_fov.to_csv(output_dir / "per_fov_leakage.csv", index=False)
    per_fov_qc.to_csv(output_dir / "per_fov_leakage_with_manual_qc.csv", index=False)
    summary.to_csv(output_dir / "summary_leakage.csv", index=False)
    stats_df.to_csv(output_dir / "unpaired_ttests.csv", index=False)
    if args.use_manual_qc:
        per_fov_for_stats.to_csv(output_dir / "per_fov_leakage_manual_qc_filtered.csv", index=False)
        summary.to_csv(output_dir / "summary_leakage_manual_qc_filtered.csv", index=False)
        stats_for_plot.to_csv(output_dir / "unpaired_ttests_manual_qc_filtered.csv", index=False)
    method.to_csv(output_dir / "analysis_method_info.csv", index=False)
    if filter_tables:
        pd.concat(filter_tables, ignore_index=True).to_csv(output_dir / "tdtomato_mask_filter_decisions.csv", index=False)

    with pd.ExcelWriter(output_dir / "facsx3_photoconversion_overlap_analysis.xlsx") as writer:
        per_fov.to_excel(writer, sheet_name="Per_FOV", index=False)
        per_fov_qc.to_excel(writer, sheet_name="Per_FOV_Manual_QC", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        stats_for_plot.to_excel(writer, sheet_name="T_Tests", index=False)
        method.to_excel(writer, sheet_name="Method", index=False)
        pairs.to_excel(writer, sheet_name="Input_Manifest", index=False)

    for repeat in sorted(per_fov_for_stats["repeat"].unique()):
        plot_repeat(per_fov_for_stats, stats_for_plot, repeat, output_dir)

    print("\nSummary:")
    print(summary.to_string(index=False))
    print("\nUnpaired t-tests:")
    print(stats_for_plot.to_string(index=False))
    print(f"\nSaved outputs to: {output_dir}")


def build_parser():
    parser = argparse.ArgumentParser(description="Analyse FACSx3 photoconversion reporter leakage from raw LIF or channel PNGs.")
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT), help="Folder containing FACSx3 repeat LIFs or pngs/")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output folder")
    parser.add_argument("--input-source", choices=["lif", "png"], default="lif", help="Use raw LIF max projections or exported PNGs")
    parser.add_argument("--dry-run", action="store_true", help="Only list matched FOV channel pairs")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from existing output tables")
    parser.add_argument(
        "--recompute-from-existing",
        action="store_true",
        help="Recompute association metrics/QC plots from existing raw projections and masks without rerunning Cellpose",
    )
    parser.add_argument(
        "--resegment-tdtomato-from-existing",
        action="store_true",
        help="Reuse existing raw projections and miRFP masks, but regenerate tdTomato masks with the configured tdTomato segmentation method",
    )
    parser.add_argument("--mirfp-channel", type=int, default=3, help="LIF channel index for miRFP703")
    parser.add_argument("--tdtomato-channel", type=int, default=2, help="LIF channel index for tdTomato")
    parser.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model-type", default="cyto2")
    parser.add_argument("--mirfp-diameter", type=float, default=22)
    parser.add_argument(
        "--tdtomato-segmentation",
        choices=["threshold", "cellpose"],
        default="threshold",
        help="tdTomato is sparse/cytoplasmic, so thresholded connected components are the default",
    )
    parser.add_argument(
        "--tdtomato-threshold-method",
        choices=["percentile", "otsu", "max_percentile_otsu"],
        default="percentile",
    )
    parser.add_argument("--tdtomato-threshold-percentile", type=float, default=99.5)
    parser.add_argument("--tdtomato-threshold-sigma", type=float, default=1.0)
    parser.add_argument("--tdtomato-threshold-closing-radius", type=int, default=1)
    parser.add_argument("--tdtomato-threshold-hole-area", type=int, default=16)
    parser.add_argument("--tdtomato-diameter", type=float, default=30)
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--mirfp-cellprob-threshold", type=float, default=-1.0)
    parser.add_argument("--tdtomato-cellprob-threshold", type=float, default=0.0)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-mask-area-mirfp", type=int, default=20)
    parser.add_argument("--min-mask-area-tdtomato", type=int, default=20)
    parser.add_argument("--tdtomato-max-area", type=int, default=8000)
    parser.add_argument("--tdtomato-min-solidity", type=float, default=0.25)
    parser.add_argument("--tdtomato-max-eccentricity", type=float, default=0.97)
    parser.add_argument("--tdtomato-min-mean-percentile", type=float, default=90)
    parser.add_argument("--tdtomato-min-max-percentile", type=float, default=99)
    parser.add_argument("--tdtomato-min-reference-overlap-pixels", type=int, default=5)
    parser.add_argument("--tdtomato-min-reference-overlap-fraction", type=float, default=0.01)
    parser.add_argument(
        "--association-radius-px",
        type=int,
        default=80,
        help="Assign cytoplasmic tdTomato masks to nearest miRFP703 nuclear territory within this many pixels",
    )
    parser.add_argument(
        "--association-fraction-threshold",
        type=float,
        default=0.10,
        help="Minimum associated tdTomato pixels divided by original miRFP703 mask area",
    )
    parser.add_argument(
        "--min-association-pixels",
        type=int,
        default=10,
        help="Minimum tdTomato pixels inside the dilated miRFP703 neighborhood",
    )
    parser.add_argument("--overlap-fraction-threshold", type=float, default=0.10)
    parser.add_argument("--min-overlap-pixels", type=int, default=10)
    parser.add_argument(
        "--manual-qc-csv",
        default=str(DEFAULT_OUTPUT_DIR / "tdtomato_qc_reviews.csv"),
        help="Review CSV produced by facsx3_review_tdtomato_qc.py",
    )
    parser.add_argument(
        "--use-manual-qc",
        action="store_true",
        help="Exclude FOVs marked fail in the manual tdTomato QC review CSV",
    )
    parser.add_argument(
        "--include-uncertain-qc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When using manual QC, keep uncertain FOVs unless disabled",
    )
    parser.add_argument("--equal-var", action="store_true", help="Use Student unpaired t-test instead of Welch")
    return parser


def main():
    args = build_parser().parse_args()
    run_analysis(args)


if __name__ == "__main__":
    main()
