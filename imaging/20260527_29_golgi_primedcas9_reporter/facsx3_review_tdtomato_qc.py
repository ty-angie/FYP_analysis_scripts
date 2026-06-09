"""
Interactive tdTomato segmentation QC for FACSx3 outputs.

The reviewer shows tdTomato masks for manual false-positive exclusion. Click a
segmented tdTomato object to toggle it as a false positive. The excluded
tdTomato label IDs are saved and can be applied later with:

    python facsx3_tdtomato_only.py --from-existing --use-manual-qc

Run:
    conda activate cellpose223
    python facsx3_review_tdtomato_qc.py

Keyboard:
    p / right arrow  mark FOV pass and go next
    f               mark FOV fail and go next
    u               mark FOV uncertain and go next
    left/backspace  previous FOV
    c               clear tdTomato object exclusions for current FOV
    s               save
    q               save and quit
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.widgets import Button


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = ROOT / "FACSx3" / "tdtomato_only_results"
DEFAULT_REVIEW_CSV = DEFAULT_RESULTS_DIR / "tdtomato_qc_reviews_size_filtered.csv"


def fov_base(row):
    return f"{row['repeat']}_{row['condition']}_{row['group']}_FOV{int(row['fov'])}"


def raw_projection_paths(results_dir, row):
    base = fov_base(row)
    root = Path(results_dir) / "raw_projections"
    return {
        "tdtomato": root / f"{base}_tdTomato_maxproj.tif",
        "mirfp": root / f"{base}_miRFP703_maxproj.tif",
    }


def mask_paths(results_dir, row):
    base = fov_base(row)
    root = Path(results_dir) / "masks"
    return {
        "tdtomato": root / f"{base}_tdTomato_masks.tif",
        "mirfp": root / f"{base}_miRFP_masks.tif",
    }


def robust_rescale(image, lower=1, upper=99.8):
    lo, hi = np.percentile(image, [lower, upper])
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0, 1).astype(np.float32)


def label_list_to_text(labels):
    labels = sorted(int(x) for x in labels if int(x) > 0)
    return ";".join(str(x) for x in labels)


def parse_label_text(value):
    if pd.isna(value) or str(value).strip() in ["", "nan"]:
        return set()
    return {int(x) for x in str(value).split(";") if x.strip().isdigit()}


def load_review_table(results_dir, review_csv):
    results_dir = Path(results_dir)
    candidates = [
        results_dir / "per_fov_tdtomato_only.csv",
        results_dir / "per_fov_tdtomato_only_manual_qc_filtered.csv",
        results_dir / "per_fov_leakage.csv",
    ]
    per_fov_path = next((path for path in candidates if path.exists()), None)
    if per_fov_path is None:
        expected = "\n".join(str(path) for path in candidates)
        raise FileNotFoundError("No per-FOV table found. Expected one of:\n" + expected)

    per_fov = pd.read_csv(per_fov_path)
    per_fov = per_fov.sort_values(["repeat", "condition", "group", "fov"]).reset_index(drop=True)
    per_fov["tdTomato_QC"] = ""
    per_fov["QC_Notes"] = ""
    per_fov["tdTomato_Excluded_IDs"] = ""

    review_csv = Path(review_csv)
    if review_csv.exists():
        prior = pd.read_csv(review_csv)
        key_cols = ["repeat", "condition", "group", "fov"]
        keep_cols = key_cols + ["tdTomato_QC", "QC_Notes", "tdTomato_Excluded_IDs"]
        prior = prior[[c for c in keep_cols if c in prior.columns]].copy()
        if not prior.empty:
            per_fov = per_fov.drop(columns=["tdTomato_QC", "QC_Notes", "tdTomato_Excluded_IDs"]).merge(
                prior,
                on=key_cols,
                how="left",
            )
            per_fov["tdTomato_QC"] = per_fov["tdTomato_QC"].fillna("")
            per_fov["QC_Notes"] = per_fov["QC_Notes"].fillna("")
            per_fov["tdTomato_Excluded_IDs"] = per_fov["tdTomato_Excluded_IDs"].fillna("")

    return per_fov


class Reviewer:
    def __init__(self, table, results_dir, review_csv):
        self.table = table
        self.results_dir = Path(results_dir)
        self.review_csv = Path(review_csv)
        self.index = self.first_unreviewed_index()
        self.current_tdtomato_mask = None
        self.excluded_ids = set()

        self.fig, self.axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
        self.fig.subplots_adjust(bottom=0.17, top=0.86, left=0.03, right=0.98, wspace=0.08)
        self.buttons = {}
        self.make_buttons()
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.show_current()

    def first_unreviewed_index(self):
        unreviewed = self.table.index[self.table["tdTomato_QC"].astype(str).str.len() == 0]
        return int(unreviewed[0]) if len(unreviewed) else 0

    def make_buttons(self):
        specs = [
            ("Pass", [0.12, 0.04, 0.09, 0.06], lambda event: self.mark("pass")),
            ("Fail", [0.22, 0.04, 0.09, 0.06], lambda event: self.mark("fail")),
            ("Uncertain", [0.32, 0.04, 0.12, 0.06], lambda event: self.mark("uncertain")),
            ("Clear Excl", [0.47, 0.04, 0.12, 0.06], lambda event: self.clear_exclusions()),
            ("Prev", [0.62, 0.04, 0.09, 0.06], lambda event: self.previous()),
            ("Next", [0.72, 0.04, 0.09, 0.06], lambda event: self.next()),
            ("Save", [0.82, 0.04, 0.09, 0.06], lambda event: self.save()),
        ]
        for label, rect, callback in specs:
            axis = self.fig.add_axes(rect)
            button = Button(axis, label)
            button.on_clicked(callback)
            self.buttons[label] = button

    def current_row(self):
        return self.table.iloc[self.index]

    def load_current_images(self):
        row = self.current_row()
        raw_paths = raw_projection_paths(self.results_dir, row)
        masks = mask_paths(self.results_dir, row)
        required = [raw_paths["tdtomato"], masks["tdtomato"]]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError("Missing required analysis output files:\n" + "\n".join(missing))
        data = {
            "tdtomato_img": tifffile.imread(raw_paths["tdtomato"]).astype(np.float32),
            "tdtomato_mask": tifffile.imread(masks["tdtomato"]).astype(np.int32),
            "mirfp_img": None,
            "mirfp_mask": None,
        }
        if raw_paths["mirfp"].exists() and masks["mirfp"].exists():
            data["mirfp_img"] = tifffile.imread(raw_paths["mirfp"]).astype(np.float32)
            data["mirfp_mask"] = tifffile.imread(masks["mirfp"]).astype(np.int32)
        return data

    def tdtomato_panel(self, image, mask, excluded_ids):
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask > 0] = [1.0, 0.72, 0.0, 0.22]
        for label in excluded_ids:
            pixels = mask == label
            overlay[pixels] = [1.0, 0.0, 0.0, 0.50]
        return robust_rescale(image), overlay

    def mirfp_panel(self, image, mask):
        if image is None or mask is None:
            return None
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask > 0] = [0.0, 0.95, 1.0, 0.18]
        return robust_rescale(image), overlay

    def show_current(self):
        row = self.current_row()
        self.excluded_ids = parse_label_text(row.get("tdTomato_Excluded_IDs", ""))
        data = self.load_current_images()
        self.current_tdtomato_mask = data["tdtomato_mask"]

        td_ax, mir_ax = self.axes
        td_ax.clear()
        mir_ax.clear()
        td_image, td_overlay = self.tdtomato_panel(data["tdtomato_img"], data["tdtomato_mask"], self.excluded_ids)
        td_ax.imshow(td_image, cmap="gray", vmin=0, vmax=1)
        td_ax.imshow(td_overlay)
        if np.any(data["tdtomato_mask"] > 0):
            td_ax.contour(data["tdtomato_mask"] > 0, levels=[0.5], colors=["#ffcc00"], linewidths=2.2)
        excluded_mask = np.isin(data["tdtomato_mask"], list(self.excluded_ids)) if self.excluded_ids else None
        if excluded_mask is not None and np.any(excluded_mask):
            td_ax.contour(excluded_mask, levels=[0.5], colors=["#ff0000"], linewidths=2.6)

        mirfp_panel = self.mirfp_panel(data["mirfp_img"], data["mirfp_mask"])
        if mirfp_panel is None:
            td_ax.set_position([0.06, 0.16, 0.88, 0.70])
            mir_ax.set_visible(False)
            mir_ax.text(
                0.5,
                0.5,
                "tdTomato-only mode\nno miRFP association used",
                ha="center",
                va="center",
                fontsize=12,
                transform=mir_ax.transAxes,
            )
        else:
            mir_ax.set_visible(True)
            td_ax.set_position([0.03, 0.17, 0.45, 0.69])
            mir_ax.set_position([0.53, 0.17, 0.45, 0.69])
            mir_image, mir_overlay = mirfp_panel
            mir_ax.imshow(mir_image, cmap="gray", vmin=0, vmax=1)
            mir_ax.imshow(mir_overlay)
            if np.any(data["mirfp_mask"] > 0):
                mir_ax.contour(data["mirfp_mask"] > 0, levels=[0.5], colors=["#00eaff"], linewidths=1.5)
        td_ax.set_title("tdTomato: gold masks, red excluded false positives", fontsize=10)
        mir_ax.set_title("Reference panel", fontsize=10)
        for ax in self.axes:
            ax.axis("off")

        status = row["tdTomato_QC"] if str(row["tdTomato_QC"]) else "not reviewed"
        title = (
            f"{self.index + 1}/{len(self.table)} | {row['repeat']} | {row['condition']} | "
            f"{row['group']} | FOV{int(row['fov'])} | FOV QC: {status} | "
            f"excluded tdTomato labels: {label_list_to_text(self.excluded_ids) or 'none'}"
        )
        self.fig.suptitle(title, fontsize=12)
        self.fig.canvas.draw_idle()

    def update_exclusion_text(self):
        self.table.loc[self.index, "tdTomato_Excluded_IDs"] = label_list_to_text(self.excluded_ids)

    def on_click(self, event):
        if event.inaxes is not self.axes[0] or event.xdata is None or event.ydata is None:
            return
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        if y < 0 or x < 0 or y >= self.current_tdtomato_mask.shape[0] or x >= self.current_tdtomato_mask.shape[1]:
            return
        label = int(self.current_tdtomato_mask[y, x])
        if label <= 0:
            return
        if label in self.excluded_ids:
            self.excluded_ids.remove(label)
        else:
            self.excluded_ids.add(label)
        self.update_exclusion_text()
        self.show_current()

    def clear_exclusions(self):
        self.excluded_ids = set()
        self.update_exclusion_text()
        self.show_current()

    def mark(self, value):
        self.update_exclusion_text()
        self.table.loc[self.index, "tdTomato_QC"] = value
        self.next()

    def previous(self):
        self.update_exclusion_text()
        self.index = max(0, self.index - 1)
        self.show_current()

    def next(self):
        self.update_exclusion_text()
        self.index = min(len(self.table) - 1, self.index + 1)
        self.show_current()

    def save(self):
        self.update_exclusion_text()
        self.review_csv.parent.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(self.review_csv, index=False)
        print(f"Saved review table: {self.review_csv}")

    def on_key(self, event):
        if event.key in ["p", "right"]:
            self.mark("pass")
        elif event.key == "f":
            self.mark("fail")
        elif event.key == "u":
            self.mark("uncertain")
        elif event.key in ["left", "backspace"]:
            self.previous()
        elif event.key == "c":
            self.clear_exclusions()
        elif event.key == "s":
            self.save()
        elif event.key == "q":
            self.save()
            plt.close(self.fig)


def main():
    parser = argparse.ArgumentParser(description="Review FACSx3 tdTomato masks and exclude false-positive tdTomato objects.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--review-csv", default=None)
    args = parser.parse_args()
    review_csv = args.review_csv or str(Path(args.results_dir) / "tdtomato_qc_reviews_size_filtered.csv")

    table = load_review_table(args.results_dir, review_csv)
    reviewer = Reviewer(table, args.results_dir, review_csv)
    print("Click tdTomato objects to toggle false-positive exclusion.")
    print("Keys: p=pass, f=fail, u=uncertain, c=clear exclusions, arrows=next/prev, s=save, q=save+quit")
    plt.show()
    reviewer.save()


if __name__ == "__main__":
    main()
