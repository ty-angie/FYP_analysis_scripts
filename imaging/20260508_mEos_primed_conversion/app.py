"""
mEos Photoconversion Analysis Pipeline
=======================================
A complete end-to-end pipeline:
  1. Parse any .lif file → extract condition/FOV structure
  2. Run Cellpose segmentation on z4 max projections (green channel)
  3. Interactive QC viewer — click to exclude dead/debris cells
  4. Background-correct and extract per-cell intensities
  5. Accumulate results across all conditions
  6. Generate publication-quality figures

Run:  python app.py
"""

import os, sys, json, re, glob
import numpy as np
import tifffile
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button
from matplotlib.patches import FancyBboxPatch
from skimage import measure, segmentation
import pandas as pd
from scipy import stats, ndimage
import warnings
warnings.filterwarnings('ignore')
from make_figures_new import make_figures, parse_condition_label
# Custom black→green colormap for fluorescence display
green_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    'black_green', ['black', '#00ff00'])
red_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    'black_red', ['black', '#ff0000'])
# ── optional cellpose ──────────────────────────────────────────────────────────
try:
    from cellpose import models as cp_models
    CELLPOSE_OK = True
except ImportError:
    CELLPOSE_OK = False

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR  = os.path.join(BASE_DIR, 'results')
TIFF_DIR     = os.path.join(BASE_DIR, 'tiffs')
FIGURES_DIR  = os.path.join(BASE_DIR, 'figures')
for d in [RESULTS_DIR, TIFF_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

MASTER_CSV   = os.path.join(RESULTS_DIR, 'all_conditions.csv')

# ── Cellpose settings ──────────────────────────────────────────────────────────
CP_MODEL         = 'cyto2'
CP_DIAMETER      = 0          # 0 = auto
CP_FLOW_THRESH   = 0.4
CP_CELLPROB      = 0.0
USE_GPU          = False
BG_PERCENTILE    = 5


def fov_sort_key(fov):
    """Sort FOV1..FOV5 numerically and keep named FOVs after numeric ones."""
    m = re.match(r'FOV(\d+)$', str(fov), re.IGNORECASE)
    if m:
        return (0, int(m.group(1)))
    return (1, str(fov).lower())


def fov_label_from_series_name(name):
    """Return FOV label from a Leica series path, e.g. FOV1 or FOV_bleached."""
    parts = name.split('/')
    for part in parts:
        if part.lower().startswith('fov') and part.lower() != 'fov':
            return re.sub(r'[^a-zA-Z0-9_]+', '_', part).strip('_')
    m = re.search(r'(FOV(?:\d+|[_-][^/]+|[A-Za-z][^/]*))', name, re.IGNORECASE)
    return m.group(1) if m else None


def process_fov_skip_arg(fov):
    fov = str(fov)
    if re.match(r'^FOV', fov, re.IGNORECASE):
        return fov
    return f'FOV{fov}'


def is_auto_skip_fov(condition, fov):
    """Experiment-specific rule: for 4% 3 min, FOV1 is anomalous; keep FOV_bleached."""
    return condition == '4__100_3min' and str(fov).lower() == 'fov1'


# ══════════════════════════════════════════════════════════════════════════════
# LIF parsing
# ══════════════════════════════════════════════════════════════════════════════

def parse_lif(lif_path):
    """
    Parse a LIF file and extract the condition label + FOV structure.
    Returns:
        condition (str)  — e.g. '2pct_100_1min'
        fov_data  (dict) — {fov_num: {'pre_z4': idx, 'post_z4': idx}}
    """
    try:
        from readlif.reader import LifFile
    except ImportError:
        sys.exit("readlif not installed. Run: pip install readlif")

    lif = LifFile(lif_path)
    series = [(i, img['name']) for i, img in enumerate(lif.image_list)]

    print(f"\nFound {len(series)} series in {os.path.basename(lif_path)}:")
    for i, name in series:
        print(f"  [{i:2d}] {name}")

    # Infer condition from first series name
    first_name = series[0][1]
    parts = first_name.split('/')
    condition_raw = parts[0] if parts else os.path.splitext(os.path.basename(lif_path))[0]
    condition = re.sub(r'[^a-zA-Z0-9_]', '_', condition_raw).strip('_')

    # Map FOV labels to series indices for pre_z4 and post_z4.
    # Accept both numeric labels (FOV1) and named labels (FOV_bleached).
    fov_data = {}
    for idx, name in series:
        fov = fov_label_from_series_name(name)
        if not fov:
            continue
        if fov not in fov_data:
            fov_data[fov] = {}
        if 'pre' in name.lower() and 'z4' in name.lower():
            fov_data[fov]['pre_z4'] = idx
        elif 'post' in name.lower() and 'z4' in name.lower():
            fov_data[fov]['post_z4'] = idx

    # Keep only FOVs that have both pre and post
    complete = {k: v for k, v in fov_data.items() if 'pre_z4' in v and 'post_z4' in v}
    print(f"\nCondition: {condition}")
    print(f"Complete FOVs (pre+post z4): {sorted(complete.keys(), key=fov_sort_key)}")
    return lif, condition, complete


# ══════════════════════════════════════════════════════════════════════════════
# Image extraction
# ══════════════════════════════════════════════════════════════════════════════

def get_maxproj(lif, series_idx, channel):
    img = lif.get_image(series_idx)
    frames = [np.array(img.get_frame(z=z, t=0, c=channel)) for z in range(img.nz)]
    return np.max(np.stack(frames), axis=0).astype(np.float32)


def extract_tiffs(lif, condition, fov_data):
    """Extract max projections (green ch=0, red ch=2, gray ch=1) for all FOVs."""
    cond_dir = os.path.join(TIFF_DIR, condition)
    os.makedirs(cond_dir, exist_ok=True)
    images = {}
    for fov, indices in sorted(fov_data.items(), key=lambda item: fov_sort_key(item[0])):
        imgs = {}
        for timepoint, idx_key in [('pre', 'pre_z4'), ('post', 'post_z4')]:
            idx = indices[idx_key]
            for ch_name, ch_num in [('green', 0), ('red', 2), ('gray', 1)]:
                key = f'{timepoint}_{ch_name}'
                tif_path = os.path.join(cond_dir, f'{fov}_{key}.tif')
                if not os.path.exists(tif_path):
                    arr = get_maxproj(lif, idx, ch_num)
                    tifffile.imwrite(tif_path, arr.astype(np.uint16))
                else:
                    arr = tifffile.imread(tif_path).astype(np.float32)
                imgs[key] = arr
        images[fov] = imgs
        print(f"  {fov}: images ready")
    return images, cond_dir


# ══════════════════════════════════════════════════════════════════════════════
# Segmentation
# ══════════════════════════════════════════════════════════════════════════════

def run_cellpose(green, gray):
    img_2ch = np.stack([green, gray], axis=-1)
    model = cp_models.Cellpose(gpu=USE_GPU, model_type=CP_MODEL)
    masks, _, _, diams = model.eval(
        img_2ch, diameter=CP_DIAMETER, channels=[1, 2],
        flow_threshold=CP_FLOW_THRESH, cellprob_threshold=CP_CELLPROB)
    return masks, diams


def run_watershed_fallback(green):
    """Watershed fallback if cellpose unavailable."""
    from skimage.filters import threshold_otsu, gaussian
    from skimage.morphology import closing, disk, remove_small_objects
    from skimage.feature import peak_local_max

    sm = gaussian(green.astype(float), sigma=2)
    thresh = threshold_otsu(sm[sm > 0]) * 0.5 if sm.max() > 0 else 0
    binary = closing(sm > thresh, disk(3))
    labeled = measure.label(binary)
    # remove tiny/huge
    for prop in measure.regionprops(labeled):
        if prop.area < 40 or prop.area > 8000:
            labeled[labeled == prop.label] = 0
    dist = ndimage.distance_transform_edt(labeled > 0)
    coords = peak_local_max(dist, min_distance=8, labels=labeled > 0)
    mk = np.zeros(dist.shape, dtype=bool)
    mk[tuple(coords.T)] = True
    markers, _ = ndimage.label(mk)
    from skimage.segmentation import watershed
    masks = watershed(-dist, markers, mask=labeled > 0)
    masks = segmentation.relabel_sequential(masks)[0]
    return masks


def get_masks(condition, fov, green, gray):
    cache = os.path.join(RESULTS_DIR, f'{condition}_{fov}_masks.npy')
    if os.path.exists(cache):
        print(f"    Loaded cached masks")
        return np.load(cache)
    if CELLPOSE_OK:
        print(f"    Running Cellpose ({CP_MODEL})...")
        masks, diams = run_cellpose(green, gray)
        print(f"    {masks.max()} cells, diam={diams:.1f}px")
    else:
        print(f"    Cellpose unavailable — using watershed fallback")
        masks = run_watershed_fallback(green)
        print(f"    {masks.max()} cells (watershed)")
    np.save(cache, masks)
    return masks


# ══════════════════════════════════════════════════════════════════════════════
# Interactive QC
# ══════════════════════════════════════════════════════════════════════════════

class QCViewer:
    COLORS = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)

    def __init__(self, condition, fov, masks, images):
        self.condition = condition
        self.fov       = fov
        self.masks     = masks
        self.images    = images
        self.excluded  = set()
        self._history  = []
        self.done      = False
        self._build()

    def _build(self):
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(26, 10),
                              num=f'{self.condition}  |  FOV {self.fov}  —  Cell QC')
        self.fig.patch.set_facecolor('#0d1117')

        gs = gridspec.GridSpec(2, 4, figure=self.fig,
                               left=0.02, right=0.98, top=0.93, bottom=0.10,
                               wspace=0.05, hspace=0.05)

        self.ax_green  = self.fig.add_subplot(gs[0, 0])  # pre green
        self.ax_red    = self.fig.add_subplot(gs[1, 0])  # post red
        self.ax_prered = self.fig.add_subplot(gs[0, 1])  # pre red
        self.ax_bf     = self.fig.add_subplot(gs[1, 1])  # brightfield
        self.ax_seg    = self.fig.add_subplot(gs[:, 2])  # segmentation
        self.ax_zoom_g = self.fig.add_subplot(gs[0, 3])  # zoom green
        self.ax_zoom_r = self.fig.add_subplot(gs[1, 3])  # zoom red

        for ax in [self.ax_green, self.ax_red, self.ax_prered, self.ax_bf,
                   self.ax_seg, self.ax_zoom_g, self.ax_zoom_r]:
            ax.axis('off')
            ax.set_facecolor('#0d1117')

        # Title
        self.fig.text(0.5, 0.97,
                      f'Condition: {self.condition}   |   FOV {self.fov}',
                      ha='center', va='top', fontsize=13, color='#e6edf3',
                      fontfamily='monospace', fontweight='bold')
        self.fig.text(0.5, 0.935,
                      'Left-click = exclude/include  |  Right-click = zoom  |  Click CONFIRM when done',
                      ha='center', va='top', fontsize=9, color='#8b949e',
                      fontfamily='monospace')

        # Buttons
        ax_btn_ok   = self.fig.add_axes([0.78, 0.02, 0.12, 0.055])
        ax_btn_undo = self.fig.add_axes([0.63, 0.02, 0.12, 0.055])
        ax_btn_reset= self.fig.add_axes([0.48, 0.02, 0.12, 0.055])

        self.btn_ok    = Button(ax_btn_ok,   '✓  CONFIRM FOV',
                                color='#238636', hovercolor='#2ea043')
        self.btn_undo  = Button(ax_btn_undo, '↩  Undo',
                                color='#21262d', hovercolor='#30363d')
        self.btn_reset = Button(ax_btn_reset,'↺  Reset all',
                                color='#21262d', hovercolor='#30363d')

        for btn in [self.btn_ok, self.btn_undo, self.btn_reset]:
            btn.label.set_fontsize(9)
            btn.label.set_fontfamily('monospace')
            btn.label.set_color('#e6edf3')

        self.btn_ok.on_clicked(self._confirm)
        self.btn_undo.on_clicked(self._undo)
        self.btn_reset.on_clicked(self._reset)

        # Status bar
        self.status_ax = self.fig.add_axes([0.02, 0.02, 0.43, 0.055])
        self.status_ax.axis('off')
        self.status_ax.set_facecolor('#161b22')
        self._status_txt = self.status_ax.text(
            0.02, 0.5, '', va='center', ha='left',
            fontsize=8.5, fontfamily='monospace', color='#79c0ff',
            transform=self.status_ax.transAxes)

        self._draw_all()
        self.fig.canvas.mpl_connect('button_press_event', self._click)

    # ── drawing ───────────────────────────────────────────────────────────────
    def _imshow(self, ax, img, cmap, title):
        ax.clear(); ax.axis('off')
        vmin = np.percentile(img[img > 0], 1) if img.max() > 0 else 0
        vmax = np.percentile(img[img > 0], 99.5) if img.max() > 0 else 1
        cmap_display = green_cmap if 'green' in title else red_cmap
        ax.imshow(img, cmap=cmap_display, vmin=vmin, vmax=vmax, origin='upper',
                  interpolation='nearest')
        ax.set_title(title, color='#8b949e', fontsize=8.5,
                     fontfamily='monospace', pad=3)

    def _draw_all(self):
        pre_g  = self.images['pre_green']
        pre_r  = self.images['pre_red']
        post_g = self.images['post_green']
        post_r = self.images['post_red']

        self._imshow(self.ax_green,  pre_g,                   green_cmap, 'pre — green channel')
        self._imshow(self.ax_red,    post_r,                  red_cmap,   'post — red channel')
        self._imshow(self.ax_prered, self.images['pre_red'],  red_cmap,   'pre — red channel')

        # Brightfield — no autoscale, raw /16
        self.ax_bf.clear(); self.ax_bf.axis('off')
        bf = self.images['pre_gray']
        bf8 = np.clip(bf / 16, 0, 255).astype(np.uint8)
        self.ax_bf.imshow(bf8, cmap='gray', origin='upper', interpolation='nearest')
        self.ax_bf.set_title('brightfield', color='#8b949e',
                             fontsize=8.5, fontfamily='monospace', pad=3)
        self._draw_seg()
        self._update_status()

    def _draw_seg(self):
        ax = self.ax_seg
        ax.clear(); ax.axis('off')
        green = self.images['pre_green']

        # Autoscale: stretch to 0.5–99.5 percentile of ALL pixels (including background)
        vmin = np.percentile(green, 0.5)
        vmax = np.percentile(green, 99.5)
        ax.imshow(green, cmap=green_cmap, vmin=vmin, vmax=vmax, origin='upper',
                  interpolation='nearest')

        props = measure.regionprops(self.masks)

        # Draw contours only — no filled overlay — so cell texture stays visible
        from skimage.segmentation import find_boundaries
        for prop in props:
            lid = prop.label
            cell_mask = self.masks == lid
            boundary = find_boundaries(cell_mask, mode='outer')
            br, bc = np.where(boundary)
            color = '#ff4444' if lid in self.excluded else '#00ffff'
            ax.scatter(bc, br, c=color, s=0.3, linewidths=0, alpha=0.85)

            # Label at centroid
            cy, cx = prop.centroid
            txt_col = '#ff4444' if lid in self.excluded else '#ffffff'
            ax.text(cx, cy, str(lid), color=txt_col, fontsize=6.5,
                    ha='center', va='center', fontweight='bold',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.12', fc='black',
                              ec='none', alpha=0.55))

        n = len(props)
        nexcl = len(self.excluded)
        ax.set_title(
            f'segmentation  |  {n} cells  |  {nexcl} excluded',
            color='#8b949e', fontsize=8.5, fontfamily='monospace', pad=3)
        self.fig.canvas.draw_idle()

    def _draw_zoom(self, label):
        for ax in [self.ax_zoom_g, self.ax_zoom_r]:
            ax.clear(); ax.axis('off')
        if label == 0:
            return
        prop = next((p for p in measure.regionprops(self.masks)
                     if p.label == label), None)
        if not prop:
            return
        minr, minc, maxr, maxc = prop.bbox
        pad = 25
        r0 = max(0, minr-pad); r1 = min(self.masks.shape[0], maxr+pad)
        c0 = max(0, minc-pad); c1 = min(self.masks.shape[1], maxc+pad)

        crop_m = self.masks[r0:r1, c0:c1]

        for ax, ch_key, cmap, lbl in [
            (self.ax_zoom_g, 'pre_green',  green_cmap, 'pre green'),
            (self.ax_zoom_r, 'post_red',   red_cmap,   'post red'),
        ]:
            crop = self.images[ch_key][r0:r1, c0:c1]
            vmin = np.percentile(crop, 0.5)
            vmax = np.percentile(crop, 99.5)
            ax.imshow(crop, cmap=cmap, vmin=vmin, vmax=vmax, origin='upper')
            from skimage.segmentation import find_boundaries
            boundary = find_boundaries(crop_m == label, mode='outer')
            br, bc = np.where(boundary)
            col_b = '#ff4444' if label in self.excluded else '#00ffff'
            ax.scatter(bc, br, c=col_b, s=0.5, linewidths=0, alpha=0.9)
            status = '✗ excluded' if label in self.excluded else '✓ included'
            ax.set_title(f'cell {label}  {lbl}  [{status}]',
                         color='#8b949e', fontsize=8, fontfamily='monospace', pad=3)
            ax.axis('off')
        self.fig.canvas.draw_idle()

    def _update_status(self):
        n = len(np.unique(self.masks)) - 1
        nexcl = len(self.excluded)
        ids = sorted(self.excluded) if self.excluded else ['none']
        self._status_txt.set_text(
            f'Cells: {n}  |  Excluded ({nexcl}): {ids}')
        self.fig.canvas.draw_idle()

    # ── events ────────────────────────────────────────────────────────────────
    def _click(self, ev):
        if ev.inaxes != self.ax_seg or ev.xdata is None:
            return
        x, y = int(ev.xdata + 0.5), int(ev.ydata + 0.5)
        if not (0 <= y < self.masks.shape[0] and 0 <= x < self.masks.shape[1]):
            return
        label = self.masks[y, x]
        if label == 0:
            return
        if ev.button == 1:
            self._history.append(frozenset(self.excluded))
            if label in self.excluded:
                self.excluded.discard(label)
                print(f'    ✓ Cell {label} re-included')
            else:
                self.excluded.add(label)
                print(f'    ✗ Cell {label} excluded')
            self._draw_seg()
            self._draw_zoom(label)
            self._update_status()
        elif ev.button == 3:
            self._draw_zoom(label)

    def _undo(self, _):
        if self._history:
            self.excluded = set(self._history.pop())
            self._draw_seg()
            self._update_status()

    def _reset(self, _):
        self._history.append(frozenset(self.excluded))
        self.excluded.clear()
        self._draw_seg()
        self._update_status()

    def _confirm(self, _):
        self.done = True
        plt.close(self.fig)

    def run(self):
        plt.show(block=True)
        return self.excluded


# ══════════════════════════════════════════════════════════════════════════════
# Intensity extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_intensities(condition, fov, masks, images, excluded):
    non_cell = masks == 0
    bg = {ch: np.percentile(images[ch][non_cell], BG_PERCENTILE)
          for ch in ['pre_green', 'pre_red', 'post_green', 'post_red']}

    records = []
    for prop in measure.regionprops(masks):
        lid = prop.label
        if lid in excluded:
            continue
        r, c = np.where(masks == lid)
        row = dict(condition=condition, fov=fov, cell_id=lid, area_px=prop.area,
                   excluded=False)
        for ch in ['pre_green', 'pre_red', 'post_green', 'post_red']:
            row[ch] = max(images[ch][r, c].mean() - bg[ch], 0)
        G_pre, G_post = row['pre_green'], row['post_green']
        R_pre, R_post = row['pre_red'],  row['post_red']
        tot = R_post + G_post
        row['PCR']         = R_post / tot if tot > 0 else np.nan
        row['delta_green'] = (G_pre - G_post) / G_pre if G_pre > 0 else np.nan
        row['delta_red']   = (R_post - R_pre) / R_pre if R_pre > 0 else np.nan
        row['RG_ratio']    = R_post / G_post if G_post > 0 else np.nan
        records.append(row)
    return records


# ══════════════════════════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def process_lif(lif_path, special_rules=None):
    """
    Process one .lif file through the full pipeline.
    special_rules: dict {fov_num: 'skip'} for conditions like 4%/3min where FOV1 is excluded
    """
    print(f'\n{"═"*60}')
    print(f' Processing: {os.path.basename(lif_path)}')
    print(f'{"═"*60}')

    lif, condition, fov_data = parse_lif(lif_path)

    # Apply special rules (e.g., skip FOV1 for bleached condition)
    if special_rules:
        for fov, action in special_rules.items():
            if action == 'skip' and fov in fov_data:
                print(f'  ⚠ {fov} skipped (special rule: {action})')
                del fov_data[fov]

    for fov in list(fov_data.keys()):
        if is_auto_skip_fov(condition, fov):
            print(f'  ⚠ {fov} skipped (4% 3 min rule: anomaly; keep FOV_bleached)')
            del fov_data[fov]

    print(f'\nExtracting TIFF max projections...')
    images_by_fov, cond_dir = extract_tiffs(lif, condition, fov_data)

    # Skip QC entirely if this condition's CSV already exists
    cond_csv = os.path.join(RESULTS_DIR, f'{condition}.csv')
    if os.path.exists(cond_csv):
        print(f'\n  ✓ CSV already exists for {condition} — skipping QC')
        print(f'  Delete {cond_csv} to reprocess this condition.')
        return []

    all_records = []
    excl_log    = {}

    for fov in sorted(fov_data.keys(), key=fov_sort_key):
        print(f'\n── FOV {fov} ─────────────────────────────')
        images = images_by_fov[fov]
        masks  = get_masks(condition, fov, images['pre_green'], images['pre_gray'])
        n_cells = masks.max()
        print(f'  {n_cells} cells to review')

        qc = QCViewer(condition, fov, masks, images)
        excluded = qc.run()
        excl_log[fov] = [int(x) for x in sorted(excluded)]
        print(f'  Confirmed. Excluded: {sorted(excluded) if excluded else "none"}')

        records = extract_intensities(condition, fov, masks, images, excluded)
        all_records.extend(records)
        print(f'  {len(records)} cells accepted')

    # Save per-condition CSV
    cond_csv = os.path.join(RESULTS_DIR, f'{condition}.csv')
    if all_records:
        df_cond = pd.DataFrame(all_records)
        df_cond.to_csv(cond_csv, index=False)
        print(f'\n✓ {len(all_records)} cells saved → {cond_csv}')

    # Save exclusion log
    excl_path = os.path.join(RESULTS_DIR, f'{condition}_exclusions.json')
    with open(excl_path, 'w') as f:
        json.dump({str(k): v for k, v in excl_log.items()}, f, indent=2)

    return all_records


def rebuild_figures():
    """Regenerate all figures from whatever CSVs exist in results/."""
    csvs = glob.glob(os.path.join(RESULTS_DIR, '*.csv'))
    # Exclude the master CSV itself to avoid double-reading
    csvs = [c for c in csvs if os.path.basename(c) != 'all_conditions.csv']
    if not csvs:
        print('No condition CSVs found yet.')
        return
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    df.to_csv(MASTER_CSV, index=False)
    print(f'\nMaster CSV: {len(df)} cells across {df["condition"].nunique()} conditions')
    print(f'Conditions: {sorted(df["condition"].unique())}')
    make_figures(df, FIGURES_DIR)


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='mEos Photoconversion Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single .lif file
  python app.py --lif path/to/file.lif

  # Process with a special rule (skip FOV1 for a bleached condition)
  python app.py --lif path/to/4pct_3min.lif --skip-fov 1

  # Only regenerate figures from existing results (no new LIF needed)
  python app.py --figures-only

  # Process multiple LIF files in sequence
  python app.py --lif file1.lif file2.lif file3.lif
        """)
    parser.add_argument('--lif', nargs='+', help='.lif file(s) to process')
    parser.add_argument('--skip-fov', nargs='+', default=[],
                        help='FOV labels to skip (e.g. --skip-fov 1 or --skip-fov FOV_bleached)')
    parser.add_argument('--figures-only', action='store_true',
                        help='Skip segmentation, just regenerate figures')
    args = parser.parse_args()

    if args.figures_only:
        print('Regenerating figures from existing results...')
        rebuild_figures()
        return

    if not args.lif:
        # Interactive mode — ask user
        print('\nmEos Photoconversion Pipeline')
        print('─'*40)
        lif_paths = []
        while True:
            p = input('\nEnter path to .lif file (or press Enter to finish): ').strip().strip('"\'')
            if not p:
                break
            if os.path.exists(p):
                lif_paths.append(p)
            else:
                print(f'  File not found: {p}')
    else:
        lif_paths = args.lif

    special_rules = {process_fov_skip_arg(fov): 'skip' for fov in args.skip_fov} if args.skip_fov else None

    for lif_path in lif_paths:
        process_lif(lif_path, special_rules=special_rules)

    print('\n\nAll LIF files processed. Generating figures...')
    rebuild_figures()


if __name__ == '__main__':
    main()
