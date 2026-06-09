"""
single_cell_app.py — Single-cell Primed Conversion Analysis
============================================================
Usage:
    python single_cell_app.py --lif path/to/file.lif --fov 2

What it does:
  1. Reads the specified LIF file and FOV
  2. Max-projects the pre/post z4 z-stacks (green, red, gray channels)
  3. Runs Cellpose segmentation on the pre-green max projection
  4. Opens an interactive panel to:
       - Tune display contrast (vmin/vmax sliders per channel)
       - Export PNGs at chosen scale
  5. Opens a cell-selection panel — click the single converted cell
  6. Extracts per-cell intensities (background-corrected)
  7. Computes metrics:
       green_loss              = (G_pre - G_post) / G_pre
       red_gain_initial_norm   = (R_post - R_pre) / (G_pre + R_pre)
       red_fold_change         = R_post / R_pre  (quality-filtered)
       conversion_fidelity     = (R_post - R_pre) / (G_pre - G_post)
  8. Outputs:
       - Representative panel PNG (pre/post green+red+merge, with inset)
       - Segmentation overlay PNG (cyan contours on fluorescence image)
       - Dot-plot figures matching the example style
       - results/single_cell_<condition>_FOV<n>.csv
"""

import os, sys, argparse, re, json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import tifffile
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.patches import Rectangle
from skimage import measure, segmentation
from skimage.segmentation import find_boundaries
from scipy import ndimage
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ── cellpose ──────────────────────────────────────────────────────────────────
try:
    from cellpose import models as cp_models
    CELLPOSE_OK = True
except ImportError:
    CELLPOSE_OK = False
    print("WARNING: cellpose not found — watershed fallback will be used")

# ── paths ──────────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
TIFF_DIR    = os.path.join(BASE_DIR, 'tiffs')
PNG_DIR     = os.path.join(BASE_DIR, 'pngs')
FIG_DIR     = os.path.join(BASE_DIR, 'figures')
for d in [RESULTS_DIR, TIFF_DIR, PNG_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Cellpose settings ──────────────────────────────────────────────────────────
CP_MODEL      = 'cyto2'
CP_DIAMETER   = 0
CP_FLOW_THRESH= 0.4
CP_CELLPROB   = 0.0
USE_GPU       = False
BG_PERCENTILE = 5
MIN_CELL_AREA = 60
MAX_CELL_AREA = 6500
WATERSHED_PEAK_DISTANCE = 11
WATERSHED_THRESH_SCALE = 0.60

GREEN_PRE_COLOR = '#88CCEE'
GREEN_POST_COLOR = '#0077BB'
RED_PRE_COLOR = '#EE9944'
RED_POST_COLOR = '#994411'
GREEN_METRIC_COLOR = '#0072B2'
RED_METRIC_COLOR = '#E69F00'
TARGET_DARK = '#202020'
PAIR_LINE = '#b8b8b8'

# ── custom colormaps ───────────────────────────────────────────────────────────
green_cmap = mcolors.LinearSegmentedColormap.from_list('blk_green', ['black','#00ff00'])
red_cmap   = mcolors.LinearSegmentedColormap.from_list('blk_red',   ['black','#ff0000'])
mag_cmap   = mcolors.LinearSegmentedColormap.from_list('blk_mag',   ['black','#ff00ff'])


def set_report_style():
    plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'axes.labelsize': 18,
        'axes.titlesize': 21,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 15,
        'figure.titlesize': 24,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'grid.linestyle': '--',
        'grid.color': '#cfcfcf',
        'grid.alpha': 0.65,
        'xtick.color': 'black',
        'ytick.color': 'black',
        'axes.labelcolor': 'black',
        'text.color': 'black',
    })


# ══════════════════════════════════════════════════════════════════════════════
# LIF parsing + image extraction
# ══════════════════════════════════════════════════════════════════════════════

def load_lif(lif_path, fov_num):
    """
    Parse LIF, find pre_z4 and post_z4 series for the given FOV,
    return max projections: pre_green, pre_red, pre_gray, post_green, post_red
    """
    try:
        from readlif.reader import LifFile
    except ImportError:
        sys.exit("readlif not installed. Run: pip install readlif")

    lif = LifFile(lif_path)
    series = [(i, img['name']) for i, img in enumerate(lif.image_list)]

    print(f"\nFound {len(series)} series:")
    for i, name in series:
        print(f"  [{i:2d}] {name}")

    # Find pre_z4 and post_z4 for this FOV
    pre_idx = post_idx = None
    for idx, name in series:
        name_l = name.lower()
        m = re.search(r'fov(\d+)', name_l)
        if not m or int(m.group(1)) != fov_num:
            continue
        if 'pre' in name_l:
            pre_idx = idx
        elif 'post' in name_l:
            post_idx = idx

    if pre_idx is None or post_idx is None:
        print(f"\nERROR: Could not find pre and post for FOV{fov_num}")
        print("Available series with FOV in name:")
        for i, name in series:
            if f'fov{fov_num}' in name.lower() or f'FOV{fov_num}' in name:
                print(f"  [{i}] {name}")
        sys.exit(1)

    print(f"\nFOV{fov_num}: pre series [{pre_idx}], post series [{post_idx}]")

    def maxproj(series_idx, ch):
        img = lif.get_image(series_idx)
        frames = [np.array(img.get_frame(z=z, t=0, c=ch)) for z in range(img.nz)]
        return np.max(np.stack(frames), axis=0).astype(np.float32)

    imgs = {
        'pre_green':  maxproj(pre_idx,  0),
        'pre_red':    maxproj(pre_idx,  2),
        'pre_gray':   maxproj(pre_idx,  1),
        'post_green': maxproj(post_idx, 0),
        'post_red':   maxproj(post_idx, 2),
        'post_gray':  maxproj(post_idx, 1),
    }

    # Infer condition label from series name
    first_name = series[0][1]
    cond_raw   = first_name.split('/')[0]
    condition  = re.sub(r'[^a-zA-Z0-9_]', '_', cond_raw).strip('_')
    print(f"Condition: {condition}")

    return imgs, condition


def _read_tif_channel(path, channel_hint):
    arr = tifffile.imread(path)
    arr = np.asarray(arr)
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            idx = 1 if channel_hint == 'green' else 0
            arr = arr[..., idx]
        elif arr.shape[0] in (3, 4):
            idx = 1 if channel_hint == 'green' else 0
            arr = arr[idx, ...]
        else:
            arr = np.max(arr, axis=0)
    return arr.astype(np.float32)


def load_max_tifs(tif_dir):
    """Load trusted pre/post max-projection TIFs from a folder."""
    tif_dir = os.path.abspath(tif_dir)
    files = {
        'pre_green': ('pre_g.tif', 'green'),
        'post_green': ('post_g.tif', 'green'),
        'pre_red': ('pre_r.tif', 'red'),
        'post_red': ('post_r.tif', 'red'),
    }
    imgs = {}
    missing = []
    for key, (fname, channel_hint) in files.items():
        path = os.path.join(tif_dir, fname)
        if not os.path.exists(path):
            missing.append(path)
            continue
        imgs[key] = _read_tif_channel(path, channel_hint)
    if missing:
        raise FileNotFoundError("Missing required max-TIF files:\n" + "\n".join(missing))
    shapes = {k: v.shape for k, v in imgs.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"All TIFs must have the same shape. Found: {shapes}")
    # No brightfield is available in this trusted max-TIF folder. Reuse green only as
    # Cellpose's optional second channel; watershed ignores it.
    imgs['pre_gray'] = imgs['pre_green']
    imgs['post_gray'] = imgs['post_green']
    condition = re.sub(r'[^a-zA-Z0-9_]+', '_', os.path.basename(tif_dir)).strip('_') or 'max_tifs'
    print(f"Loaded trusted max-TIFs from {tif_dir}:")
    for key in ['pre_green', 'pre_red', 'post_green', 'post_red']:
        print(f"  {key}: shape={imgs[key].shape}, min={imgs[key].min():.3g}, max={imgs[key].max():.3g}")
    return imgs, condition


def default_lims_from_images(imgs):
    """Use common green and red display scales from already-scaled trusted TIFs."""
    green_min = min(float(imgs['pre_green'].min()), float(imgs['post_green'].min()), 0.0)
    green_max = max(float(imgs['pre_green'].max()), float(imgs['post_green'].max()), 1.0)
    red_min = min(float(imgs['pre_red'].min()), float(imgs['post_red'].min()), 0.0)
    red_max = max(float(imgs['pre_red'].max()), float(imgs['post_red'].max()), 1.0)
    return {
        'pre_green': (green_min, green_max),
        'post_green': (green_min, green_max),
        'pre_red': (red_min, red_max),
        'post_red': (red_min, red_max),
    }


def export_scaled_pngs_no_scale_bar(imgs, lims, condition, fov_num):
    from PIL import Image
    out_dir = os.path.join(PNG_DIR, f'{condition}_FOV{fov_num}')
    os.makedirs(out_dir, exist_ok=True)

    def to_rgb8(arr, cmap, lim):
        norm = plt.Normalize(vmin=lim[0], vmax=lim[1])
        rgba = cmap(norm(arr))
        return (rgba[:, :, :3] * 255).astype(np.uint8)

    def merge_rgb8(green_arr, red_arr, green_lim, red_lim):
        g = np.clip((green_arr - green_lim[0]) / max(green_lim[1] - green_lim[0], 1e-9), 0, 1)
        r = np.clip((red_arr - red_lim[0]) / max(red_lim[1] - red_lim[0], 1e-9), 0, 1)
        rgb = np.zeros((*green_arr.shape, 3), dtype=np.uint8)
        rgb[:, :, 0] = (r * 255).astype(np.uint8)
        rgb[:, :, 1] = (g * 255).astype(np.uint8)
        return rgb

    specs = [
        ('pre_green', green_cmap, 'scaled_pre_green.png'),
        ('post_green', green_cmap, 'scaled_post_green.png'),
        ('pre_red', red_cmap, 'scaled_pre_red.png'),
        ('post_red', red_cmap, 'scaled_post_red.png'),
    ]
    for key, cmap, fname in specs:
        Image.fromarray(to_rgb8(imgs[key], cmap, lims[key])).save(os.path.join(out_dir, fname))
    Image.fromarray(merge_rgb8(imgs['pre_green'], imgs['pre_red'], lims['pre_green'], lims['pre_red'])).save(
        os.path.join(out_dir, 'scaled_pre_merge.png'))
    Image.fromarray(merge_rgb8(imgs['post_green'], imgs['post_red'], lims['post_green'], lims['post_red'])).save(
        os.path.join(out_dir, 'scaled_post_merge.png'))
    print(f"  Scaled PNGs exported without scale bars → {out_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# Segmentation
# ══════════════════════════════════════════════════════════════════════════════

def run_cellpose(green, gray):
    if not hasattr(cp_models, 'Cellpose'):
        raise RuntimeError(
            "single_cell_app.py requires Cellpose 3 with the cyto2 API "
            "(models.Cellpose). It looks like Cellpose 4 was imported instead. "
            "Run this script from the Python/conda environment where Cellpose 3.x is installed."
        )
    try:
        import cellpose
        version = getattr(cellpose, 'version_str', None) or getattr(cellpose, '__version__', 'unknown')
        print(f"  Cellpose import: {version}")
    except Exception:
        pass
    model  = cp_models.Cellpose(gpu=USE_GPU, model_type=CP_MODEL)
    if gray is None or np.array_equal(green, gray):
        masks, _, _, diams = model.eval(
            green.astype(np.float32), diameter=CP_DIAMETER, channels=[0, 0],
            flow_threshold=CP_FLOW_THRESH, cellprob_threshold=CP_CELLPROB)
        return masks, diams

    img2ch = np.stack([green, gray], axis=-1)
    masks, _, _, diams = model.eval(
        img2ch, diameter=CP_DIAMETER, channels=[1, 2],
        flow_threshold=CP_FLOW_THRESH, cellprob_threshold=CP_CELLPROB)
    return masks, diams


def run_watershed(green):
    from skimage.filters import threshold_otsu, gaussian
    from skimage.morphology import remove_small_objects, remove_small_holes
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    sm = gaussian(green.astype(float), sigma=1.2)
    positive = sm[sm > np.percentile(sm, 1)]
    if positive.size == 0:
        return np.zeros_like(green, dtype=np.int32)
    sm = sm - np.percentile(positive, 1)
    sm[sm < 0] = 0
    thresh = threshold_otsu(sm[sm > 0]) * WATERSHED_THRESH_SCALE if sm.max() > 0 else 0
    binary = sm > thresh
    binary = remove_small_objects(binary, MIN_CELL_AREA)
    binary = remove_small_holes(binary, area_threshold=80)

    dist = ndimage.distance_transform_edt(binary)
    coords = peak_local_max(dist, min_distance=WATERSHED_PEAK_DISTANCE, threshold_abs=3, labels=binary)
    mk = np.zeros(dist.shape, dtype=bool)
    if len(coords) == 0:
        coords = peak_local_max(sm, min_distance=max(WATERSHED_PEAK_DISTANCE, 3), threshold_abs=np.percentile(sm[sm > 0], 70), labels=binary)
    if len(coords) == 0:
        return measure.label(binary).astype(np.int32)
    mk[tuple(coords.T)] = True
    markers, _ = ndimage.label(mk)
    masks = watershed(-dist, markers, mask=binary)
    for prop in measure.regionprops(masks):
        if prop.area < MIN_CELL_AREA or prop.area > MAX_CELL_AREA:
            masks[masks == prop.label] = 0
    masks = segmentation.relabel_sequential(masks)[0].astype(np.int32)
    return masks


def mask_is_bad(masks, image_shape):
    if masks.max() < 3:
        return True
    total = image_shape[0] * image_shape[1]
    largest = max((p.area for p in measure.regionprops(masks)), default=0)
    return largest / total > 0.18


def get_masks(condition, fov_num, green, gray, force_rerun=False, method='auto'):
    cache = os.path.join(
        RESULTS_DIR,
        f'{condition}_FOV{fov_num}_{method}_min{MIN_CELL_AREA}_max{MAX_CELL_AREA}_peak{WATERSHED_PEAK_DISTANCE}_thr{WATERSHED_THRESH_SCALE:.2f}_masks.npy'
    )
    if os.path.exists(cache) and not force_rerun:
        print("  Loaded cached masks")
        return np.load(cache)
    method = method.lower()
    if method not in {'auto', 'cellpose', 'watershed'}:
        raise ValueError("--seg-method must be one of: auto, cellpose, watershed")

    if CELLPOSE_OK and method in {'auto', 'cellpose'}:
        print(f"  Running Cellpose ({CP_MODEL})...")
        masks, diams = run_cellpose(green, gray)
        print(f"  {masks.max()} cells detected, diam={diams:.1f}px")
        if method == 'auto' and mask_is_bad(masks, green.shape):
            print("  Cellpose returned a whole-organoid/low-count mask; using watershed splitter instead...")
            masks = run_watershed(green)
            print(f"  {masks.max()} cells detected by watershed")
    else:
        print("  Running watershed splitter...")
        masks = run_watershed(green)
        print(f"  {masks.max()} cells detected")
    np.save(cache, masks)
    return masks


# ══════════════════════════════════════════════════════════════════════════════
# Interactive contrast tuner + PNG export
# ══════════════════════════════════════════════════════════════════════════════

class ContrastTuner:
    """
    Interactive panel with sliders for vmin/vmax per channel.
    Shows pre_green, post_green, pre_red, post_red side by side.
    Export button saves PNGs with chosen scale.
    """
    def __init__(self, imgs, condition, fov_num):
        self.imgs      = imgs
        self.condition = condition
        self.fov_num   = fov_num
        self.done      = False
        self._updating = False

        # Initial percentile-based limits
        def limits(arr):
            v = arr[arr > 0]
            if len(v) == 0:
                return 0, 1
            return float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5))

        self.lims = {
            'pre_green':  limits(imgs['pre_green']),
            'post_green': limits(imgs['post_green']),
            'pre_red':    limits(imgs['pre_red']),
            'post_red':   limits(imgs['post_red']),
        }
        self._build()

    def _build(self):
        plt.style.use('default')
        self.fig = plt.figure(figsize=(22, 10),
                              num='Contrast Tuner — adjust sliders, then Export & Continue')
        self.fig.patch.set_facecolor('#f8f8f8')

        # Image axes: 2 rows x 4 cols
        gs_top = gridspec.GridSpec(2, 4, figure=self.fig,
                                   left=0.04, right=0.98,
                                   top=0.88, bottom=0.36,
                                   wspace=0.06, hspace=0.08)
        self.ax_imgs = {}
        self.img_artists = {}
        channels = ['pre_green','post_green','pre_red','post_red']
        titles   = ['Pre — Green','Post — Green','Pre — Red','Post — Red']
        cmaps    = [green_cmap, green_cmap, red_cmap, red_cmap]
        rows     = [0, 0, 1, 1]
        cols     = [0, 1, 2, 3]

        # Re-arrange: pre_green, post_green top row; pre_red, post_red bottom row
        # Actually show: col0=pre_green, col1=post_green, col2=pre_red, col3=post_red
        for ch, title, cmap, row, col in zip(channels, titles, cmaps, rows, cols):
            ax = self.fig.add_subplot(gs_top[row, col])
            vmin, vmax = self.lims[ch]
            artist = ax.imshow(self.imgs[ch], cmap=cmap, vmin=vmin, vmax=vmax,
                               origin='upper', interpolation='nearest')
            ax.set_title(title, fontsize=10, pad=4)
            ax.axis('off')
            self.ax_imgs[ch] = ax
            self.img_artists[ch] = artist

        # Sliders — 4 channels x 2 sliders each
        slider_specs = [
            ('pre_green',  0.30, '#4CAF50'),
            ('post_green', 0.22, '#2196F3'),
            ('pre_red',    0.14, '#FF9800'),
            ('post_red',   0.06, '#F44336'),
        ]
        self.sliders_min = {}
        self.sliders_max = {}

        for ch, ypos, col in slider_specs:
            arr    = self.imgs[ch]
            arr_max = max(float(arr.max()), 1.0)
            vmin, vmax = self.lims[ch]

            ax_min = self.fig.add_axes([0.12, ypos,      0.36, 0.020])
            ax_max = self.fig.add_axes([0.12, ypos-0.032, 0.36, 0.020])

            sl_min = Slider(ax_min, f'{ch} vmin', 0, arr_max * 0.5,
                            valinit=vmin, color=col)
            sl_max = Slider(ax_max, f'{ch} vmax', arr_max * 0.1, arr_max,
                            valinit=vmax, color=col)
            sl_min.on_changed(lambda v, c=ch: self._update(c))
            sl_max.on_changed(lambda v, c=ch: self._update(c))
            self.sliders_min[ch] = sl_min
            self.sliders_max[ch] = sl_max

        # Buttons
        ax_export = self.fig.add_axes([0.58, 0.06, 0.17, 0.06])
        ax_cont   = self.fig.add_axes([0.78, 0.06, 0.17, 0.06])
        self.btn_export = Button(ax_export, '💾  Export PNGs',
                                 color='#1976D2', hovercolor='#1565C0')
        self.btn_cont   = Button(ax_cont,   '▶  Continue',
                                 color='#388E3C', hovercolor='#2E7D32')
        for btn in [self.btn_export, self.btn_cont]:
            btn.label.set_color('white')
            btn.label.set_fontsize(10)
        self.btn_export.on_clicked(self._export)
        self.btn_cont.on_clicked(self._continue)

        self.fig.text(0.5, 0.95,
                      f'Contrast Tuner  |  {self.condition}  FOV {self.fov_num}',
                      ha='center', fontsize=13, fontweight='bold')
        self.fig.text(0.5, 0.92,
                      'Each image has independent min/max scaling',
                      ha='center', fontsize=9, color='#555')

    def _set_slider_silent(self, slider, value):
        eventson = slider.eventson
        slider.eventson = False
        slider.set_val(value)
        slider.eventson = eventson

    def _update_artist(self, ch):
        vmin, vmax = self.lims[ch]
        self.img_artists[ch].set_clim(vmin=vmin, vmax=vmax)

    def _update(self, ch):
        if self._updating:
            return
        self._updating = True
        vmin = self.sliders_min[ch].val
        vmax = self.sliders_max[ch].val
        if vmax <= vmin:
            vmax = vmin + max(1.0, abs(vmin) * 0.01)
            self._set_slider_silent(self.sliders_max[ch], vmax)
        self.lims[ch] = (vmin, vmax)

        self._update_artist(ch)
        self._updating = False
        self.fig.canvas.draw_idle()

    def _to_rgb8(self, arr, cmap, vmin, vmax):
        norm  = plt.Normalize(vmin=vmin, vmax=vmax)
        rgba  = cmap(norm(arr))
        return (rgba[:, :, :3] * 255).astype(np.uint8)

    def _merge_rgb8(self, green_arr, red_arr, green_lim, red_lim):
        g = np.clip((green_arr - green_lim[0]) / max(green_lim[1] - green_lim[0], 1e-9), 0, 1)
        r = np.clip((red_arr - red_lim[0]) / max(red_lim[1] - red_lim[0], 1e-9), 0, 1)
        rgb = np.zeros((*green_arr.shape, 3), dtype=np.uint8)
        rgb[:, :, 0] = (r * 255).astype(np.uint8)
        rgb[:, :, 1] = (g * 255).astype(np.uint8)
        return rgb

    def _export(self, _):
        from PIL import Image
        out_dir = os.path.join(PNG_DIR, f'{self.condition}_FOV{self.fov_num}')
        os.makedirs(out_dir, exist_ok=True)
        specs = [
            ('pre_green',  green_cmap, 'scaled_pre_green.png'),
            ('post_green', green_cmap, 'scaled_post_green.png'),
            ('pre_red',    red_cmap,   'scaled_pre_red.png'),
            ('post_red',   red_cmap,   'scaled_post_red.png'),
        ]
        for ch, cmap, fname in specs:
            rgb = self._to_rgb8(self.imgs[ch], cmap,
                                self.lims[ch][0], self.lims[ch][1])
            Image.fromarray(rgb).save(os.path.join(out_dir, fname))

        pre_merge = self._merge_rgb8(self.imgs['pre_green'], self.imgs['pre_red'],
                                     self.lims['pre_green'], self.lims['pre_red'])
        post_merge = self._merge_rgb8(self.imgs['post_green'], self.imgs['post_red'],
                                      self.lims['post_green'], self.lims['post_red'])
        Image.fromarray(pre_merge).save(os.path.join(out_dir, 'scaled_pre_merge.png'))
        Image.fromarray(post_merge).save(os.path.join(out_dir, 'scaled_post_merge.png'))

        # Brightfield — linear 16→8
        bf8 = np.clip(self.imgs['pre_gray'] / 16, 0, 255).astype(np.uint8)
        bf_rgb = np.stack([bf8]*3, axis=-1)
        Image.fromarray(bf_rgb).save(os.path.join(out_dir, 'scaled_brightfield.png'))

        print(f"  PNGs exported → {out_dir}")
        self._saved_lims = dict(self.lims)

    def _continue(self, _):
        self._saved_lims = dict(self.lims)
        self.done = True
        plt.close(self.fig)

    def run(self):
        plt.show(block=True)
        return getattr(self, '_saved_lims', dict(self.lims))


# ══════════════════════════════════════════════════════════════════════════════
# Cell selector — click the target converted cell
# ══════════════════════════════════════════════════════════════════════════════

class CellSelector:
    """
    Shows segmentation overlay on pre_green.
    User clicks the single primed-converted cell.
    Right-click to zoom.
    """
    def __init__(self, imgs, masks, lims, condition, fov_num):
        self.imgs      = imgs
        self.masks     = masks
        self.lims      = lims
        self.condition = condition
        self.fov_num   = fov_num
        self.target    = None
        self.excluded  = set()
        self._history  = []
        self._build()

    def _build(self):
        plt.style.use('default')
        self.fig = plt.figure(figsize=(20, 9),
                              num='Cell Selector — click the converted cell')
        self.fig.patch.set_facecolor('white')

        gs = gridspec.GridSpec(2, 3, figure=self.fig,
                               left=0.02, right=0.98,
                               top=0.92, bottom=0.10,
                               wspace=0.05, hspace=0.05)

        self.ax_seg    = self.fig.add_subplot(gs[:, 1])
        self.ax_pg     = self.fig.add_subplot(gs[0, 0])
        self.ax_pr     = self.fig.add_subplot(gs[1, 0])
        self.ax_zoom_g = self.fig.add_subplot(gs[0, 2])
        self.ax_zoom_r = self.fig.add_subplot(gs[1, 2])

        for ax in [self.ax_seg, self.ax_pg, self.ax_pr,
                   self.ax_zoom_g, self.ax_zoom_r]:
            ax.axis('off')

        # Side panels
        self._show(self.ax_pg, self.imgs['pre_green'],  green_cmap,
                   self.lims['pre_green'], 'Pre — green')
        self._show(self.ax_pr, self.imgs['pre_red'],   red_cmap,
                   self.lims['pre_red'],  'Pre red')

        self._draw_seg()

        # Buttons
        ax_ok   = self.fig.add_axes([0.78, 0.02, 0.13, 0.06])
        ax_undo = self.fig.add_axes([0.62, 0.02, 0.13, 0.06])
        self.btn_ok   = Button(ax_ok,   '✓  Confirm selection',
                               color='#388E3C', hovercolor='#2E7D32')
        self.btn_undo = Button(ax_undo, '↩  Undo',
                               color='#757575', hovercolor='#616161')
        for btn in [self.btn_ok, self.btn_undo]:
            btn.label.set_color('white')
            btn.label.set_fontsize(9)
        self.btn_ok.on_clicked(self._confirm)
        self.btn_undo.on_clicked(self._undo)

        self.status = self.fig.add_axes([0.02, 0.02, 0.57, 0.06])
        self.status.axis('off')
        self._status_txt = self.status.text(
            0.01, 0.5, 'Left-click = select target  |  Shift+left-click = exclude/dead cell  |  Right-click = zoom',
            va='center', fontsize=9, color='#333')

        self.fig.text(0.5, 0.96,
                      f'Cell Selector  |  {self.condition}  FOV {self.fov_num}  '
                      f'|  {self.masks.max()} cells',
                      ha='center', fontsize=12, fontweight='bold')

        self.fig.canvas.mpl_connect('button_press_event', self._click)

    def _show(self, ax, arr, cmap, lim, title):
        ax.clear(); ax.axis('off')
        ax.imshow(arr, cmap=cmap, vmin=lim[0], vmax=lim[1],
                  origin='upper', interpolation='nearest')
        ax.set_title(title, fontsize=9, pad=3)

    def _draw_seg(self):
        ax = self.ax_seg
        ax.clear(); ax.axis('off')
        g = self.imgs['pre_green']
        ax.imshow(g, cmap=green_cmap,
                  vmin=self.lims['pre_green'][0],
                  vmax=self.lims['pre_green'][1],
                  origin='upper', interpolation='nearest')

        # Draw contours
        for prop in measure.regionprops(self.masks):
            lid = prop.label
            boundary = find_boundaries(self.masks == lid, mode='outer')
            br, bc = np.where(boundary)
            if lid in self.excluded:
                color = '#777777'
            else:
                color = '#ff4444' if lid == self.target else '#00ffff'
            ax.scatter(bc, br, c=color, s=0.4, linewidths=0, alpha=0.9)
            cy, cx = prop.centroid
            txt_col = '#777777' if lid in self.excluded else ('#ff4444' if lid == self.target else 'white')
            ax.text(cx, cy, str(lid), color=txt_col, fontsize=6,
                    ha='center', va='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.1', fc='black',
                              ec='none', alpha=0.5))

        n = self.masks.max()
        t = f'Target: Cell {self.target}' if self.target else 'No cell selected'
        ax.set_title(f'Segmentation  |  {n} cells  |  {t}  |  excluded: {len(self.excluded)}',
                     fontsize=9, pad=3)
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
        pad = 30
        r0 = max(0, minr-pad); r1 = min(self.masks.shape[0], maxr+pad)
        c0 = max(0, minc-pad); c1 = min(self.masks.shape[1], maxc+pad)
        crop_m = self.masks[r0:r1, c0:c1]

        for ax, ch_key, cmap, lim_key, lbl in [
            (self.ax_zoom_g, 'pre_green', green_cmap, 'pre_green', 'pre green'),
            (self.ax_zoom_r, 'post_red',  red_cmap,  'post_red',  'post red'),
        ]:
            crop = self.imgs[ch_key][r0:r1, c0:c1]
            ax.imshow(crop, cmap=cmap,
                      vmin=self.lims[lim_key][0],
                      vmax=self.lims[lim_key][1],
                      origin='upper')
            boundary = find_boundaries(crop_m == label, mode='outer')
            br, bc   = np.where(boundary)
            col_b = '#ff4444' if label == self.target else '#00ffff'
            ax.scatter(bc, br, c=col_b, s=0.6, linewidths=0, alpha=0.9)
            status = '★ TARGET' if label == self.target else f'cell {label}'
            ax.set_title(f'{lbl}  [{status}]', fontsize=8, pad=3)
            ax.axis('off')
        self.fig.canvas.draw_idle()

    def _click(self, ev):
        if ev.inaxes not in {self.ax_seg, self.ax_pg, self.ax_pr} or ev.xdata is None:
            return
        x, y = int(ev.xdata + 0.5), int(ev.ydata + 0.5)
        if not (0 <= y < self.masks.shape[0] and 0 <= x < self.masks.shape[1]):
            return
        label = self.masks[y, x]
        if label == 0:
            if ev.button == 1 and ev.key == 'shift':
                self._status_txt.set_text(
                    'No segmented label at that position. It will not be included as a cell datapoint.')
                self.fig.canvas.draw_idle()
            return
        if ev.button == 1 and ev.key == 'shift':
            self._history.append(('exclude', label in self.excluded, label))
            if label in self.excluded:
                self.excluded.remove(label)
                print(f"  Restored cell/artifact: {label}")
            else:
                self.excluded.add(label)
                if self.target == label:
                    self.target = None
                print(f"  Excluded dead/artifact cell: {label}")
            self._draw_seg()
            if self.target:
                self._draw_zoom(self.target)
            self._status_txt.set_text(
                f'Excluded: {sorted(self.excluded)}  |  Shift+click again to restore')
            self.fig.canvas.draw_idle()
        elif ev.button == 1:
            self._history.append(self.target)
            self.target = label
            print(f"  Selected target: Cell {label}")
            self._draw_seg()
            self._draw_zoom(label)
            self._status_txt.set_text(
                f'Target cell: {label}  |  Click again to change  |  '
                f'Right-click for zoom')
            self.fig.canvas.draw_idle()
        elif ev.button == 3:
            self._draw_zoom(label)

    def _undo(self, _):
        if self._history:
            item = self._history.pop()
            if isinstance(item, tuple) and item[0] == 'exclude':
                _, was_excluded, label = item
                if was_excluded:
                    self.excluded.add(label)
                else:
                    self.excluded.discard(label)
            else:
                self.target = item
            self._draw_seg()
            if self.target:
                self._draw_zoom(self.target)

    def _confirm(self, _):
        if self.target is None:
            print("  No cell selected — please click a cell first")
            return
        plt.close(self.fig)

    def run(self):
        plt.show(block=True)
        return self.target, self.excluded


# ══════════════════════════════════════════════════════════════════════════════
# Intensity extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_all_cells(masks, imgs, target_label, excluded_labels=None):
    """Extract per-cell intensities and metrics. Returns DataFrame."""
    excluded_labels = set(excluded_labels or [])
    non_cell = masks == 0
    bg = {ch: np.percentile(imgs[ch][non_cell], BG_PERCENTILE)
          for ch in ['pre_green','pre_red','post_green','post_red']}

    records = []
    for prop in measure.regionprops(masks):
        lid  = prop.label
        if lid in excluded_labels:
            continue
        r, c = np.where(masks == lid)
        row  = dict(cell_id=lid,
                    area_px=prop.area,
                    is_target=(lid == target_label))
        for ch in ['pre_green','pre_red','post_green','post_red']:
            row[ch] = max(imgs[ch][r, c].mean() - bg[ch], 0)

        G_pre, G_post = row['pre_green'], row['post_green']
        R_pre, R_post = row['pre_red'],   row['post_red']
        denom_init    = (G_pre + R_pre) if (G_pre + R_pre) > 0 else np.nan
        denom_gloss   = G_pre if G_pre > 0 else np.nan
        denom_fidel   = (G_pre - G_post) if (G_pre - G_post) > 1e-6 else np.nan

        row['green_loss']            = (G_pre - G_post) / denom_gloss if denom_gloss else np.nan
        row['red_gain_initial_norm'] = (R_post - R_pre) / denom_init  if denom_init else np.nan
        row['red_fold_change']       = R_post / R_pre                  if R_pre > 0 else np.nan
        row['conversion_fidelity']   = (R_post - R_pre) / denom_fidel  if denom_fidel else np.nan
        row['PCR']                   = R_post / (R_post + G_post)       if (R_post + G_post) > 0 else np.nan

        records.append(row)

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# Segmentation overlay PNG (for report)
# ══════════════════════════════════════════════════════════════════════════════

def export_segmentation_png(imgs, masks, lims, target_label,
                             condition, fov_num):
    """Export publication-quality segmentation overlay on pre_green."""
    from PIL import Image as PILImage, ImageDraw, ImageFont

    out_dir = os.path.join(PNG_DIR, f'{condition}_FOV{fov_num}')
    os.makedirs(out_dir, exist_ok=True)

    # Render base image
    g = imgs['pre_green']
    norm  = plt.Normalize(vmin=lims['pre_green'][0], vmax=lims['pre_green'][1])
    rgba  = green_cmap(norm(g))
    base  = (rgba[:, :, :3] * 255).astype(np.uint8)

    # Draw contours
    overlay = base.copy()
    for prop in measure.regionprops(masks):
        lid      = prop.label
        boundary = find_boundaries(masks == lid, mode='outer')
        br, bc   = np.where(boundary)
        color    = (255, 50, 50) if lid == target_label else (0, 220, 220)
        overlay[br, bc] = color

    # Labels via PIL
    img_pil = PILImage.fromarray(overlay)
    draw    = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype('arial.ttf', 12)
    except Exception:
        font = ImageFont.load_default()

    for prop in measure.regionprops(masks):
        cy, cx = prop.centroid
        col = (255, 80, 80) if prop.label == target_label else (255, 255, 255)
        draw.text((cx-4, cy-6), str(prop.label), fill=col, font=font)

    out_path = os.path.join(out_dir, 'segmentation_overlay.png')
    img_pil.save(out_path)
    print(f"  Segmentation overlay → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Representative panel figure (like example image)
# ══════════════════════════════════════════════════════════════════════════════

def make_representative_panel(imgs, masks, lims, df, target_label,
                               condition, fov_num):
    """
    Produces a panel like the example image:
    Row A: full FOV — pre green | pre red | pre merge
               post green | post red | post merge
    Row B: inset of target cell (zoom)
    Row C-E: dot plots (D, E like example)
    """
    target_prop = next((p for p in measure.regionprops(masks)
                        if p.label == target_label), None)
    if target_prop is None:
        print("  WARNING: target cell not found in masks")
        return

    fig = plt.figure(figsize=(14, 16), facecolor='white')
    fig.suptitle(f'Single-Cell Prime Conversion  |  {condition}  FOV {fov_num}',
                 fontsize=13, fontweight='bold', y=0.99)

    gs = gridspec.GridSpec(4, 3, figure=fig,
                           left=0.06, right=0.97,
                           top=0.95, bottom=0.06,
                           hspace=0.35, wspace=0.08)

    def show(ax, arr, cmap, vmin, vmax, title, scale_bar=True):
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax,
                  origin='upper', interpolation='nearest')
        ax.set_title(title, fontsize=9, pad=4, fontweight='bold')
        ax.axis('off')
        if scale_bar:
            h, w = arr.shape
            bar_len = int(w * 0.15)
            ax.plot([w*0.05, w*0.05+bar_len], [h*0.92, h*0.92],
                    color='white', lw=2)

    def make_merge(green_arr, red_arr, g_lim, r_lim):
        """Green + red merge as RGB."""
        gnorm = np.clip((green_arr - g_lim[0]) / max(g_lim[1]-g_lim[0], 1), 0, 1)
        rnorm = np.clip((red_arr   - r_lim[0]) / max(r_lim[1]-r_lim[0], 1), 0, 1)
        rgb   = np.zeros((*green_arr.shape, 3), dtype=float)
        rgb[:,:,1] = gnorm   # green channel → G
        rgb[:,:,0] = rnorm   # red channel → R
        return np.clip(rgb, 0, 1)

    vg = lims['pre_green']
    vr = lims['post_red']

    # ── Row A: full FOV ───────────────────────────────────────────────────────
    ax_titles = ['Pre — green', 'Pre — red', 'Pre merge',
                 'Post — green', 'Post — red', 'Post merge']
    row_a_data = [
        (imgs['pre_green'],  green_cmap, vg,  False),
        (imgs['pre_red'],    red_cmap,   vr,  False),
        (None, None, None, True),                      # merge handled below
        (imgs['post_green'], green_cmap, vg,  False),
        (imgs['post_red'],   red_cmap,   vr,  False),
        (None, None, None, True),
    ]
    for i, (title, (arr, cmap, lim, is_merge)) in enumerate(
            zip(ax_titles, row_a_data)):
        row = i // 3
        col = i % 3
        ax  = fig.add_subplot(gs[row, col])
        ax.set_title(title, fontsize=9, pad=4, fontweight='bold')
        ax.axis('off')
        if is_merge:
            if row == 0:
                merge = make_merge(imgs['pre_green'],  imgs['pre_red'],  vg, vr)
            else:
                merge = make_merge(imgs['post_green'], imgs['post_red'], vg, vr)
            ax.imshow(merge, origin='upper', interpolation='nearest')
        else:
            ax.imshow(arr, cmap=cmap, vmin=lim[0], vmax=lim[1],
                      origin='upper', interpolation='nearest')

        # Red box around target cell
        if target_prop:
            minr, minc, maxr, maxc = target_prop.bbox
            rect = Rectangle((minc, minr), maxc-minc, maxr-minr,
                              linewidth=1.5, edgecolor='red', facecolor='none')
            ax.add_patch(rect)

        h, w = imgs['pre_green'].shape
        bar_len = int(w * 0.12)
        ax.plot([w*0.04, w*0.04+bar_len], [h*0.93, h*0.93],
                color='white', lw=2)

    # ── Row B: inset of target cell ───────────────────────────────────────────
    minr, minc, maxr, maxc = target_prop.bbox
    pad = max(20, int((maxr-minr) * 0.4))
    r0  = max(0, minr-pad); r1 = min(imgs['pre_green'].shape[0], maxr+pad)
    c0  = max(0, minc-pad); c1 = min(imgs['pre_green'].shape[1], maxc+pad)

    inset_titles = ['Pre green', 'Pre red', 'Post green', 'Post red']
    inset_data   = [
        (imgs['pre_green'][r0:r1,c0:c1],  green_cmap, vg),
        (imgs['pre_red'][r0:r1,c0:c1],    red_cmap,   vr),
        (imgs['post_green'][r0:r1,c0:c1], green_cmap, vg),
        (imgs['post_red'][r0:r1,c0:c1],   red_cmap,   vr),
    ]
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[2, :],
                                            wspace=0.05)
    for i, (title, (crop, cmap, lim)) in enumerate(zip(inset_titles, inset_data)):
        ax = fig.add_subplot(gs_b[i])
        ax.imshow(crop, cmap=cmap, vmin=lim[0], vmax=lim[1],
                  origin='upper', interpolation='nearest')
        ax.set_title(f'(B) {title}', fontsize=9, pad=4, fontweight='bold')
        ax.axis('off')
        # Contour of target cell
        crop_m   = masks[r0:r1, c0:c1]
        boundary = find_boundaries(crop_m == target_label, mode='outer')
        br, bc   = np.where(boundary)
        ax.scatter(bc, br, c='white', s=0.5, linewidths=0, alpha=0.9)

    # ── Rows C-D: dot plots ───────────────────────────────────────────────────
    # D: post_red intensity pre vs post (paired, with target highlighted)
    # E: red fold change per cell

    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3, :],
                                            wspace=0.3)

    # Plot D — pre vs post red intensity, paired lines
    ax_d = fig.add_subplot(gs_d[0])
    target_row  = df[df['cell_id'] == target_label]
    other_rows  = df[df['cell_id'] != target_label]

    for _, row in other_rows.iterrows():
        ax_d.plot([0, 1], [row['pre_red'], row['post_red']],
                  color='#bbbbbb', lw=0.8, alpha=0.6, zorder=1)
        ax_d.scatter([0], [row['pre_red']],  color='#cccccc', s=30,
                     edgecolors='none', zorder=2)
        ax_d.scatter([1], [row['post_red']], color='#E91E63', s=30,
                     edgecolors='none', zorder=2)

    if len(target_row) > 0:
        tr = target_row.iloc[0]
        ax_d.plot([0, 1], [tr['pre_red'], tr['post_red']],
                  color='red', lw=2.0, zorder=5)
        ax_d.scatter([0], [tr['pre_red']],  color='white', s=60,
                     edgecolors='red', linewidths=1.5, zorder=6)
        ax_d.scatter([1], [tr['post_red']], color='red', s=80,
                     edgecolors='white', linewidths=1.0, zorder=6)

    # Mean bars
    ax_d.hlines(other_rows['pre_red'].mean(),  -0.15, 0.15,
                colors='black', lw=2, zorder=4)
    ax_d.hlines(other_rows['post_red'].mean(), 0.85,  1.15,
                colors='black', lw=2, zorder=4)

    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels(['Pre', 'Post'], fontsize=10)
    ax_d.set_xlim(-0.3, 1.3)
    ax_d.set_ylabel('mEos red intensity\n(BG-subtracted AU)', fontsize=9)
    ax_d.set_title('(D) Red intensity pre vs post', fontsize=10, fontweight='bold')
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.set_ylim(bottom=0)

    # Plot E — red fold change per cell
    ax_e = fig.add_subplot(gs_d[1])
    ax_e.axhline(1, color='#aaaaaa', lw=1, ls='--', zorder=1,
                 label='fold = 1')

    fold_others = other_rows['red_fold_change'].dropna()
    fold_target = target_row['red_fold_change'].values

    rng    = np.random.default_rng(42)
    jitter = rng.uniform(-0.06, 0.06, len(fold_others))
    ax_e.scatter(jitter, fold_others, color='#E91E63', s=35,
                 edgecolors='none', alpha=0.8, zorder=3)
    ax_e.hlines(fold_others.mean(), -0.15, 0.15, colors='black', lw=2, zorder=4)

    if len(fold_target) > 0 and not np.isnan(fold_target[0]):
        ax_e.scatter([0], fold_target, color='red', s=90,
                     edgecolors='white', linewidths=1.5, zorder=5,
                     label=f'Target (cell {target_label})')

    ax_e.set_xlim(-0.4, 0.4)
    ax_e.set_xticks([0])
    ax_e.set_xticklabels(['Segmented cells'], fontsize=10)
    ax_e.set_ylabel('mEos red fold change\n(post / pre)', fontsize=9)
    ax_e.set_title('(E) Red fold change', fontsize=10, fontweight='bold')
    ax_e.legend(fontsize=8, frameon=False)
    ax_e.spines['top'].set_visible(False)
    ax_e.spines['right'].set_visible(False)
    ax_e.set_ylim(bottom=0)

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    out_path = os.path.join(FIG_DIR,
                            f'representative_panel_{condition}_FOV{fov_num}.pdf')
    fig.savefig(out_path, facecolor='white', dpi=200)
    fig.savefig(out_path.replace('.pdf', '.png'), facecolor='white', dpi=200)
    plt.close(fig)
    print(f"  Representative panel → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Dot-plot metrics figure
# ══════════════════════════════════════════════════════════════════════════════

def make_metrics_dotplot(df, target_label, condition, fov_num):
    """
    Dot plot per cell for green_loss, red_gain_initial_norm, red_fold_change,
    conversion_fidelity — target cell highlighted in red.
    """
    metrics = [
        ('green_loss',          'Green loss\n(G_pre − G_post)/G_pre',    '#0072B2'),
        ('red_gain_initial_norm','Red gain\n(R_post − R_pre)/(G_pre+R_pre)', '#E69F00'),
        ('red_fold_change',     'Red fold change\nR_post/R_pre',         '#CC79A7'),
        ('conversion_fidelity', 'Conversion fidelity\n(R_post−R_pre)/(G_pre−G_post)', '#009E73'),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5), facecolor='white')
    fig.suptitle(f'Per-Cell Metrics  |  {condition}  FOV {fov_num}\n'
                 f'Red dot = target cell (cell {target_label})',
                 fontsize=12, fontweight='bold', y=1.02)

    rng = np.random.default_rng(42)

    for ax, (col, ylabel, color) in zip(axes, metrics):
        others = df[df['cell_id'] != target_label][col].dropna()
        target = df[df['cell_id'] == target_label][col].dropna()

        jitter = rng.uniform(-0.08, 0.08, len(others))
        ax.scatter(jitter, others, color=color, s=35,
                   edgecolors='white', linewidths=0.5, alpha=0.85, zorder=3)

        # Mean bar
        if len(others) > 0:
            ax.hlines(others.mean(), -0.2, 0.2, colors='black', lw=2, zorder=4)

        # Target
        if len(target) > 0:
            ax.scatter([0], target.values, color='red', s=90,
                       edgecolors='white', linewidths=1.5, zorder=5)

        ax.set_xlim(-0.4, 0.4)
        ax.set_xticks([0])
        ax.set_xticklabels(['Cells'], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR,
                            f'metrics_dotplot_{condition}_FOV{fov_num}.pdf')
    fig.savefig(out_path, facecolor='white', dpi=200)
    fig.savefig(out_path.replace('.pdf', '.png'), facecolor='white', dpi=200)
    plt.close(fig)
    print(f"  Metrics dot plot → {out_path}")


def make_report_raw_intensity_dotplot(df, target_label, condition, fov_num):
    """Two-panel paired dot plot for BG-corrected raw green/red intensities."""
    set_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), facecolor='white')
    fig.suptitle('Raw Channel Intensities - Pre vs Post Photoconversion',
                 fontsize=25, fontweight='bold', y=0.98)

    rng = np.random.default_rng(42)
    configs = [
        (axes[0], 'pre_green', 'post_green', GREEN_PRE_COLOR, GREEN_POST_COLOR,
         'Green channel', 'Pre-PC green', 'Post-PC green'),
        (axes[1], 'pre_red', 'post_red', RED_PRE_COLOR, RED_POST_COLOR,
         'Red channel', 'Pre-PC red', 'Post-PC red'),
    ]
    for ax, pre_col, post_col, c_pre, c_post, title, pre_label, post_label in configs:
        others = df[df['cell_id'] != target_label]
        target = df[df['cell_id'] == target_label]

        for _, row in others.iterrows():
            j = rng.uniform(-0.025, 0.025)
            ax.plot([0 + j, 1 + j], [row[pre_col], row[post_col]],
                    color=PAIR_LINE, lw=0.9, alpha=0.45, zorder=1)

        ax.scatter(np.zeros(len(others)) + rng.normal(0, 0.035, len(others)),
                   others[pre_col], s=44, color=c_pre, edgecolors='white',
                   linewidths=0.4, alpha=0.9, label=pre_label, zorder=3)
        ax.scatter(np.ones(len(others)) + rng.normal(0, 0.035, len(others)),
                   others[post_col], s=44, color=c_post, edgecolors='white',
                   linewidths=0.4, alpha=0.9, label=post_label, zorder=3)

        if not target.empty:
            tr = target.iloc[0]
            ax.plot([0, 1], [tr[pre_col], tr[post_col]],
                    color=TARGET_DARK, lw=1.8, zorder=5)
            ax.scatter([0], [tr[pre_col]], s=92, color=c_pre,
                       edgecolors=TARGET_DARK, linewidths=2.0, zorder=6)
            ax.scatter([1], [tr[post_col]], s=92, color=c_post,
                       edgecolors=TARGET_DARK, linewidths=2.0, zorder=6)

        for x, col, color in [(0, pre_col, c_pre), (1, post_col, c_post)]:
            ax.hlines(df[col].mean(), x - 0.18, x + 0.18,
                      color=color, lw=4, zorder=4)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Pre PC', 'Post PC'], rotation=0, ha='center')
        ax.set_ylabel('Mean intensity (BG-subtracted a.u.)')
        ax.set_title(title, pad=14)
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)

    legend_handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN_PRE_COLOR,
               markeredgecolor='white', markersize=8, label='Pre-PC green'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN_POST_COLOR,
               markeredgecolor='white', markersize=8, label='Post-PC green'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=RED_PRE_COLOR,
               markeredgecolor='white', markersize=8, label='Pre-PC red'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=RED_POST_COLOR,
               markeredgecolor='white', markersize=8, label='Post-PC red'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN_POST_COLOR,
               markeredgecolor=TARGET_DARK, markeredgewidth=1.8, markersize=9, label='Target cell'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.84),
               ncol=5, frameon=False, handlelength=1.0, columnspacing=1.1)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.68, wspace=0.30)
    out_path = os.path.join(FIG_DIR, f'report_raw_intensity_dotplot_{condition}_FOV{fov_num}.png')
    fig.savefig(out_path, facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    fig.savefig(out_path.replace('.png', '.pdf'), facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)
    print(f"  Report raw intensity dot plot → {out_path}")


def make_report_metric_dotplot(df, target_label, condition, fov_num):
    """Two-panel metric dot plot matching the original thesis-style examples."""
    set_report_style()
    metric_cols = ['green_loss', 'red_gain_initial_norm']
    outliers = df.copy()
    outliers['negative_green_loss'] = outliers['green_loss'] < 0
    outliers['negative_red_gain_initial_norm'] = outliers['red_gain_initial_norm'] < 0
    outliers = outliers[outliers[['negative_green_loss', 'negative_red_gain_initial_norm']].any(axis=1)]
    outliers.to_csv(os.path.join(RESULTS_DIR, f'negative_metric_outliers_{condition}_FOV{fov_num}.csv'), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.4), facecolor='white')
    fig.suptitle('Prime Conversion Metrics - Single-Cell Dot Plots',
                 fontsize=24, fontweight='bold', y=0.985)
    rng = np.random.default_rng(43)
    configs = [
        (axes[0], 'green_loss', 'Green Loss', '(G_pre - G_post) / G_pre', GREEN_METRIC_COLOR),
        (axes[1], 'red_gain_initial_norm', 'Initial-Normalized Red Gain',
         '(R_post - R_pre) / (G_pre + R_pre)', RED_METRIC_COLOR),
    ]
    for ax, col, title, ylabel, color in configs:
        plot_df = df[df[col] >= 0].copy()
        if plot_df.empty:
            ax.text(0.5, 0.5, 'No nonnegative values', transform=ax.transAxes,
                    ha='center', va='center', fontsize=18, color='black')
            ax.set_axis_off()
            continue

        others = plot_df[plot_df['cell_id'] != target_label]
        target = plot_df[plot_df['cell_id'] == target_label]

        x = rng.normal(0, 0.045, len(others))
        ax.scatter(x, others[col], s=52, color=color, edgecolors='white',
                   linewidths=0.45, alpha=0.86, zorder=3)
        ax.hlines(plot_df[col].mean(), -0.16, 0.16, color=color,
                  lw=4, alpha=0.62, zorder=4)
        if not target.empty and pd.notna(target.iloc[0][col]):
            ax.scatter([0], [target.iloc[0][col]], s=110, color=color,
                       edgecolors=TARGET_DARK, linewidths=2.2, zorder=6)

        ax.set_xticks([0])
        ax.set_xticklabels(['Post-PC segmented cells'], rotation=0, ha='center')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=14)
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.78, wspace=0.32)
    out_path = os.path.join(FIG_DIR, f'report_metrics_dotplot_{condition}_FOV{fov_num}.png')
    fig.savefig(out_path, facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    fig.savefig(out_path.replace('.png', '.pdf'), facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)
    print(f"  Report metric dot plot → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global MIN_CELL_AREA, MAX_CELL_AREA, WATERSHED_PEAK_DISTANCE, WATERSHED_THRESH_SCALE
    parser = argparse.ArgumentParser(
        description='Single-cell primed conversion analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python single_cell_app.py --lif data/organoid.lif --fov 2
  python single_cell_app.py --lif data/organoid.lif --fov 2 --reseg
  python single_cell_app.py --lif data/organoid.lif --fov 2 --seg-method watershed --reseg
  python single_cell_app.py --tif-dir .\\fov2_max_tifs --fov 2 --seg-method watershed --reseg
        """)
    parser.add_argument('--lif', help='Path to .lif file')
    parser.add_argument('--tif-dir', help='Folder with trusted pre_g/pre_r/post_g/post_r max-projection TIFs')
    parser.add_argument('--fov', default=2, type=int, help='FOV number')
    parser.add_argument('--reseg', action='store_true',
                        help='Force re-run of Cellpose (ignore cached masks)')
    parser.add_argument('--seg-method', default='auto',
                        choices=['auto', 'cellpose', 'watershed'],
                        help='Segmentation method. auto falls back to watershed if Cellpose returns one giant object.')
    parser.add_argument('--peak-distance', default=WATERSHED_PEAK_DISTANCE, type=int,
                        help='Watershed seed spacing in pixels. Smaller values split more cells.')
    parser.add_argument('--min-cell-area', default=MIN_CELL_AREA, type=int,
                        help='Minimum segmented cell area in pixels.')
    parser.add_argument('--max-cell-area', default=MAX_CELL_AREA, type=int,
                        help='Maximum segmented cell area in pixels.')
    parser.add_argument('--threshold-scale', default=WATERSHED_THRESH_SCALE, type=float,
                        help='Multiplier for Otsu threshold before watershed. Lower values include dimmer cells.')
    args = parser.parse_args()
    if not args.lif and not args.tif_dir:
        parser.error('provide either --lif or --tif-dir')

    MIN_CELL_AREA = args.min_cell_area
    MAX_CELL_AREA = args.max_cell_area
    WATERSHED_PEAK_DISTANCE = args.peak_distance
    WATERSHED_THRESH_SCALE = args.threshold_scale

    print(f'\n{"═"*60}')
    print(f' Single-Cell Prime Conversion Analysis')
    if args.tif_dir:
        print(f' TIF dir: {os.path.basename(os.path.abspath(args.tif_dir))}  |  FOV: {args.fov}')
    else:
        print(f' LIF: {os.path.basename(args.lif)}  |  FOV: {args.fov}')
    print(f'{"═"*60}')

    # 1. Load images
    if args.tif_dir:
        print('\n[1/6] Loading trusted max-projection TIFs...')
        imgs, condition = load_max_tifs(args.tif_dir)
        lims = default_lims_from_images(imgs)
        export_scaled_pngs_no_scale_bar(imgs, lims, condition, args.fov)
    else:
        print('\n[1/6] Loading LIF and computing max projections...')
        imgs, condition = load_lif(args.lif, args.fov)

    # 2. Segmentation
    print('\n[2/6] Segmenting cells...')
    masks = get_masks(condition, args.fov,
                      imgs['pre_green'], imgs['pre_gray'],
                      force_rerun=args.reseg,
                      method=args.seg_method)

    # 3. Contrast tuner
    print('\n[3/6] Opening contrast tuner — adjust display, then click Continue...')
    tuner = ContrastTuner(imgs, condition, args.fov)
    lims  = tuner.run()

    # 4. Cell selector
    print('\n[4/6] Opening cell selector — click the converted cell...')
    selector    = CellSelector(imgs, masks, lims, condition, args.fov)
    target_label, excluded_labels = selector.run()

    if target_label is None:
        print('  No cell selected. Exiting.')
        sys.exit(0)
    print(f'  Target cell confirmed: {target_label}')
    if excluded_labels:
        print(f'  Excluded cells/artifacts: {sorted(excluded_labels)}')

    # 5. Extract intensities
    print('\n[5/6] Extracting per-cell intensities and metrics...')
    df = extract_all_cells(masks, imgs, target_label, excluded_labels)
    df['condition'] = condition
    df['fov']       = args.fov

    csv_path = os.path.join(RESULTS_DIR,
                            f'single_cell_{condition}_FOV{args.fov}.csv')
    df.to_csv(csv_path, index=False)
    print(f'  {len(df)} cells → {csv_path}')

    # Print target cell summary
    tr = df[df['cell_id'] == target_label].iloc[0]
    print(f'\n  Target cell {target_label} metrics:')
    print(f'    green_loss            = {tr["green_loss"]:.3f}')
    print(f'    red_gain_initial_norm = {tr["red_gain_initial_norm"]:.4f}')
    print(f'    red_fold_change       = {tr["red_fold_change"]:.2f}')
    print(f'    conversion_fidelity   = {tr["conversion_fidelity"]:.3f}')
    print(f'    PCR                   = {tr["PCR"]:.3f}')

    # 6. Figures
    print('\n[6/6] Generating figures...')
    export_segmentation_png(imgs, masks, lims, target_label, condition, args.fov)
    make_representative_panel(imgs, masks, lims, df, target_label, condition, args.fov)
    make_metrics_dotplot(df, target_label, condition, args.fov)
    make_report_raw_intensity_dotplot(df, target_label, condition, args.fov)
    make_report_metric_dotplot(df, target_label, condition, args.fov)

    print(f'\n✓ Done! All outputs in:')
    print(f'  figures/  → representative panel + metrics dot plot')
    print(f'  pngs/     → individual channel PNGs + segmentation overlay')
    print(f'  results/  → per-cell CSV')


def main():
    parser = argparse.ArgumentParser(
        description='Single-cell primed conversion analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python single_cell_app.py --lif data/organoid.lif --fov 2
  python single_cell_app.py --lif data/organoid.lif --fov 2 --seg-method watershed --reseg
  python single_cell_app.py --tif-dir .\\fov2_max_tifs --fov 2 --seg-method watershed --reseg
        """)
    parser.add_argument('--lif', help='Path to .lif file')
    parser.add_argument('--tif-dir', help='Folder with trusted pre_g/pre_r/post_g/post_r max-projection TIFs')
    parser.add_argument('--fov', default=2, type=int, help='FOV number')
    parser.add_argument('--reseg', action='store_true',
                        help='Force re-run segmentation (ignore cached masks)')
    parser.add_argument('--seg-method', default='auto',
                        choices=['auto', 'cellpose', 'watershed'],
                        help='Segmentation method. auto falls back to watershed if Cellpose returns one giant object.')
    args = parser.parse_args()
    if not args.lif and not args.tif_dir:
        parser.error('provide either --lif or --tif-dir')

    print('\n' + '=' * 60)
    print(' Single-Cell Prime Conversion Analysis')
    if args.tif_dir:
        print(f' TIF dir: {os.path.basename(os.path.abspath(args.tif_dir))}  |  FOV: {args.fov}')
    else:
        print(f' LIF: {os.path.basename(args.lif)}  |  FOV: {args.fov}')
    print('=' * 60)

    if args.tif_dir:
        print('\n[1/6] Loading trusted max-projection TIFs...')
        imgs, condition = load_max_tifs(args.tif_dir)
        lims = default_lims_from_images(imgs)
        export_scaled_pngs_no_scale_bar(imgs, lims, condition, args.fov)
    else:
        print('\n[1/6] Loading LIF and computing max projections...')
        imgs, condition = load_lif(args.lif, args.fov)

    print('\n[2/6] Segmenting cells...')
    masks = get_masks(condition, args.fov,
                      imgs['pre_green'], imgs['pre_gray'],
                      force_rerun=args.reseg,
                      method=args.seg_method)

    if args.tif_dir:
        print('\n[3/6] Skipping contrast tuner; using trusted TIF scaling...')
    else:
        print('\n[3/6] Opening contrast tuner - adjust display, then click Continue...')
        tuner = ContrastTuner(imgs, condition, args.fov)
        lims = tuner.run()

    print('\n[4/6] Opening cell selector - click the converted cell...')
    selector = CellSelector(imgs, masks, lims, condition, args.fov)
    target_label, excluded_labels = selector.run()
    if target_label is None:
        print('  No cell selected. Exiting.')
        sys.exit(0)
    print(f'  Target cell confirmed: {target_label}')
    if excluded_labels:
        print(f'  Excluded cells/artifacts: {sorted(excluded_labels)}')

    print('\n[5/6] Extracting per-cell intensities and metrics...')
    df = extract_all_cells(masks, imgs, target_label, excluded_labels)
    df['condition'] = condition
    df['fov'] = args.fov
    csv_path = os.path.join(RESULTS_DIR, f'single_cell_{condition}_FOV{args.fov}.csv')
    df.to_csv(csv_path, index=False)
    print(f'  {len(df)} cells -> {csv_path}')

    tr = df[df['cell_id'] == target_label].iloc[0]
    print(f'\n  Target cell {target_label} metrics:')
    print(f'    green_loss            = {tr["green_loss"]:.3f}')
    print(f'    red_gain_initial_norm = {tr["red_gain_initial_norm"]:.4f}')
    print(f'    red_fold_change       = {tr["red_fold_change"]:.2f}')
    print(f'    conversion_fidelity   = {tr["conversion_fidelity"]:.3f}')
    print(f'    PCR                   = {tr["PCR"]:.3f}')

    print('\n[6/6] Generating figures...')
    export_segmentation_png(imgs, masks, lims, target_label, condition, args.fov)
    make_representative_panel(imgs, masks, lims, df, target_label, condition, args.fov)
    make_metrics_dotplot(df, target_label, condition, args.fov)
    make_report_raw_intensity_dotplot(df, target_label, condition, args.fov)
    make_report_metric_dotplot(df, target_label, condition, args.fov)

    print('\nDone! All outputs in:')
    print('  figures/  -> representative panel + report dot plots')
    print('  pngs/     -> individual scaled channel PNGs + segmentation overlay')
    print('  results/  -> per-cell CSV')


def _timepoint_bg(imgs, masks, timepoint):
    non_cell = masks == 0
    bg = {}
    for ch in ['green', 'red']:
        key = f'{timepoint}_{ch}'
        vals = imgs[key][non_cell]
        bg[key] = float(np.percentile(vals, BG_PERCENTILE)) if vals.size else 0.0
    return bg


def extract_dual_timepoint_cells(masks_by_tp, imgs, selection, excluded_by_tp, condition, fov_num):
    rows = []
    for tp in ['pre', 'post']:
        masks = masks_by_tp[tp]
        bg = _timepoint_bg(imgs, masks, tp)
        excluded = set(excluded_by_tp.get(tp, set()))
        for prop in measure.regionprops(masks):
            if prop.label in excluded:
                continue
            rr, cc = prop.coords[:, 0], prop.coords[:, 1]
            row = {
                'condition': condition,
                'fov': fov_num,
                'timepoint': tp,
                'cell_id': int(prop.label),
                'is_target': int(prop.label) == selection.get(tp),
                'area_px': int(prop.area),
                'centroid_y': float(prop.centroid[0]),
                'centroid_x': float(prop.centroid[1]),
                'green': max(float(imgs[f'{tp}_green'][rr, cc].mean() - bg[f'{tp}_green']), 0.0),
                'red': max(float(imgs[f'{tp}_red'][rr, cc].mean() - bg[f'{tp}_red']), 0.0),
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    pre = df[df['timepoint'] == 'pre']
    post = df[df['timepoint'] == 'post'].copy()
    base_green = float(pre['green'].median()) if not pre.empty else np.nan
    base_red = float(pre['red'].median()) if not pre.empty else np.nan
    post['green_loss_vs_pre_median'] = (base_green - post['green']) / max(base_green, 1e-9)
    post['red_gain_initial_norm_vs_pre_median'] = (post['red'] - base_red) / max(base_green + base_red, 1e-9)
    post['post_red_fraction'] = post['red'] / (post['red'] + post['green']).clip(lower=1e-9)
    df = df.merge(
        post[['timepoint', 'cell_id', 'green_loss_vs_pre_median', 'red_gain_initial_norm_vs_pre_median', 'post_red_fraction']],
        on=['timepoint', 'cell_id'],
        how='left'
    )

    selected_metrics = {}
    pre_target = df[(df['timepoint'] == 'pre') & (df['is_target'])]
    post_target = df[(df['timepoint'] == 'post') & (df['is_target'])]
    if not pre_target.empty and not post_target.empty:
        pre_row = pre_target.iloc[0]
        post_row = post_target.iloc[0]
        selected_metrics = {
            'pre_cell_id': int(pre_row['cell_id']),
            'post_cell_id': int(post_row['cell_id']),
            'pre_green': pre_row['green'],
            'post_green': post_row['green'],
            'pre_red': pre_row['red'],
            'post_red': post_row['red'],
            'green_loss_selected': (pre_row['green'] - post_row['green']) / max(pre_row['green'], 1e-9),
            'red_gain_initial_norm_selected': (post_row['red'] - pre_row['red']) / max(pre_row['green'] + pre_row['red'], 1e-9),
            'red_fold_change_selected': post_row['red'] / max(pre_row['red'], 1e-9),
            'post_red_fraction_selected': post_row['red'] / max(post_row['red'] + post_row['green'], 1e-9),
        }
        pd.DataFrame([selected_metrics]).to_csv(
            os.path.join(RESULTS_DIR, f'dual_selected_metrics_{condition}_FOV{fov_num}.csv'),
            index=False
        )
    return df


class DualCellSelector:
    def __init__(self, imgs, masks_by_tp, lims, condition, fov_num):
        self.imgs = imgs
        self.masks_by_tp = masks_by_tp
        self.lims = lims
        self.condition = condition
        self.fov_num = fov_num
        self.selection = {'pre': None, 'post': None}
        self.excluded = {'pre': set(), 'post': set()}
        self._build()

    def _build(self):
        self.fig = plt.figure(figsize=(18, 9), num='Select target cells - pre and post')
        gs = gridspec.GridSpec(2, 3, figure=self.fig, left=0.03, right=0.98, top=0.90, bottom=0.10, wspace=0.06, hspace=0.08)
        self.axes = {
            'pre_seg': self.fig.add_subplot(gs[:, 0]),
            'post_seg': self.fig.add_subplot(gs[:, 1]),
            'pre_zoom': self.fig.add_subplot(gs[0, 2]),
            'post_zoom': self.fig.add_subplot(gs[1, 2]),
        }
        for ax in self.axes.values():
            ax.axis('off')
        self._draw_all()

        ax_ok = self.fig.add_axes([0.72, 0.02, 0.18, 0.055])
        self.btn_ok = Button(ax_ok, 'Confirm selections', color='#388E3C', hovercolor='#2E7D32')
        self.btn_ok.label.set_color('white')
        self.btn_ok.on_clicked(self._confirm)
        self.fig.canvas.mpl_connect('button_press_event', self._click)
        self.fig.text(
            0.5, 0.95,
            f'Select Target Cells | {self.condition} FOV {self.fov_num} | left-click target, Shift+click exclude',
            ha='center', fontsize=13, fontweight='bold'
        )

    def _draw_seg(self, tp):
        ax = self.axes[f'{tp}_seg']
        ax.clear(); ax.axis('off')
        ax.imshow(self.imgs[f'{tp}_green'], cmap=green_cmap,
                  vmin=self.lims[f'{tp}_green'][0], vmax=self.lims[f'{tp}_green'][1],
                  origin='upper', interpolation='nearest')
        masks = self.masks_by_tp[tp]
        for prop in measure.regionprops(masks):
            lid = int(prop.label)
            boundary = find_boundaries(masks == lid, mode='outer')
            br, bc = np.where(boundary)
            if lid in self.excluded[tp]:
                color = '#777777'
            elif lid == self.selection[tp]:
                color = '#ff4444'
            else:
                color = '#00ffff'
            ax.scatter(bc, br, c=color, s=0.4, linewidths=0, alpha=0.9)
            cy, cx = prop.centroid
            ax.text(cx, cy, str(lid), color='white', fontsize=6, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.1', fc='black', ec='none', alpha=0.45))
        chosen = self.selection[tp] if self.selection[tp] else 'none'
        ax.set_title(f'{tp} segmentation | target: {chosen} | excluded: {len(self.excluded[tp])}',
                     fontsize=10, fontweight='bold')

    def _draw_zoom(self, tp):
        ax = self.axes[f'{tp}_zoom']
        ax.clear(); ax.axis('off')
        label = self.selection[tp]
        if not label:
            ax.set_title(f'{tp} target zoom', fontsize=10)
            return
        masks = self.masks_by_tp[tp]
        prop = next((p for p in measure.regionprops(masks) if p.label == label), None)
        if prop is None:
            return
        minr, minc, maxr, maxc = prop.bbox
        pad = 35
        r0 = max(0, minr - pad); r1 = min(masks.shape[0], maxr + pad)
        c0 = max(0, minc - pad); c1 = min(masks.shape[1], maxc + pad)
        green = self.imgs[f'{tp}_green'][r0:r1, c0:c1]
        red = self.imgs[f'{tp}_red'][r0:r1, c0:c1]
        g = np.clip((green - self.lims[f'{tp}_green'][0]) / max(self.lims[f'{tp}_green'][1] - self.lims[f'{tp}_green'][0], 1e-9), 0, 1)
        r = np.clip((red - self.lims[f'{tp}_red'][0]) / max(self.lims[f'{tp}_red'][1] - self.lims[f'{tp}_red'][0], 1e-9), 0, 1)
        rgb = np.zeros((*green.shape, 3), dtype=float)
        rgb[:, :, 0] = r
        rgb[:, :, 1] = g
        ax.imshow(rgb, origin='upper', interpolation='nearest')
        crop_m = masks[r0:r1, c0:c1]
        br, bc = np.where(find_boundaries(crop_m == label, mode='outer'))
        ax.scatter(bc, br, c='white', s=0.8, linewidths=0)
        ax.set_title(f'{tp} target cell {label}', fontsize=10, fontweight='bold')

    def _draw_all(self):
        for tp in ['pre', 'post']:
            self._draw_seg(tp)
            self._draw_zoom(tp)
        self.fig.canvas.draw_idle()

    def _click(self, ev):
        if ev.inaxes not in {self.axes['pre_seg'], self.axes['post_seg']} or ev.xdata is None:
            return
        tp = 'pre' if ev.inaxes == self.axes['pre_seg'] else 'post'
        masks = self.masks_by_tp[tp]
        x, y = int(ev.xdata + 0.5), int(ev.ydata + 0.5)
        if not (0 <= y < masks.shape[0] and 0 <= x < masks.shape[1]):
            return
        label = int(masks[y, x])
        if label == 0:
            return
        if ev.button == 1 and ev.key == 'shift':
            if label in self.excluded[tp]:
                self.excluded[tp].remove(label)
                print(f'  Restored {tp} cell/artifact {label}')
            else:
                self.excluded[tp].add(label)
                if self.selection[tp] == label:
                    self.selection[tp] = None
                print(f'  Excluded {tp} cell/artifact {label}')
        elif ev.button == 1:
            self.selection[tp] = label
            print(f'  Selected {tp} target: cell {label}')
        self._draw_all()

    def _confirm(self, _):
        if not self.selection['pre'] or not self.selection['post']:
            print('  Select both pre and post target cells before confirming.')
            return
        plt.close(self.fig)

    def run(self):
        plt.show(block=True)
        return self.selection, self.excluded


def make_dual_report_raw_intensity_dotplot(df, selection, condition, fov_num):
    set_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), facecolor='white')
    fig.suptitle('Raw Channel Intensities - Pre vs Post Photoconversion',
                 fontsize=25, fontweight='bold', y=0.98)
    rng = np.random.default_rng(44)
    for ax, ch, c_pre, c_post, title in [
        (axes[0], 'green', GREEN_PRE_COLOR, GREEN_POST_COLOR, 'Green channel'),
        (axes[1], 'red', RED_PRE_COLOR, RED_POST_COLOR, 'Red channel'),
    ]:
        pre = df[df['timepoint'] == 'pre']
        post = df[df['timepoint'] == 'post']
        ax.scatter(np.zeros(len(pre)) + rng.normal(0, 0.035, len(pre)), pre[ch],
                   s=44, color=c_pre, edgecolors='white', linewidths=0.4, alpha=0.9, label=f'Pre-PC {ch}', zorder=3)
        ax.scatter(np.ones(len(post)) + rng.normal(0, 0.035, len(post)), post[ch],
                   s=44, color=c_post, edgecolors='white', linewidths=0.4, alpha=0.9, label=f'Post-PC {ch}', zorder=3)
        pre_t = pre[pre['cell_id'] == selection['pre']]
        post_t = post[post['cell_id'] == selection['post']]
        if not pre_t.empty and not post_t.empty:
            y0 = float(pre_t.iloc[0][ch]); y1 = float(post_t.iloc[0][ch])
            ax.plot([0, 1], [y0, y1], color=TARGET_DARK, lw=1.8, zorder=5)
            ax.scatter([0], [y0], s=95, color=c_pre, edgecolors=TARGET_DARK, linewidths=2.0, zorder=6)
            ax.scatter([1], [y1], s=95, color=c_post, edgecolors=TARGET_DARK, linewidths=2.0, zorder=6)
        ax.hlines(pre[ch].mean(), -0.18, 0.18, color=c_pre, lw=4, zorder=4)
        ax.hlines(post[ch].mean(), 0.82, 1.18, color=c_post, lw=4, zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Pre PC', 'Post PC'], rotation=0, ha='center')
        ax.set_ylabel('Mean intensity (BG-subtracted a.u.)')
        ax.set_title(title, pad=14)
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(bottom=0)
    legend_handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN_PRE_COLOR,
               markeredgecolor='white', markersize=8, label='Pre-PC green'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN_POST_COLOR,
               markeredgecolor='white', markersize=8, label='Post-PC green'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=RED_PRE_COLOR,
               markeredgecolor='white', markersize=8, label='Pre-PC red'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=RED_POST_COLOR,
               markeredgecolor='white', markersize=8, label='Post-PC red'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREEN_POST_COLOR,
               markeredgecolor=TARGET_DARK, markeredgewidth=1.8, markersize=9, label='Target cell'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.84),
               ncol=5, frameon=False, handlelength=1.0, columnspacing=1.1)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.68, wspace=0.30)
    out = os.path.join(FIG_DIR, f'dual_report_raw_intensity_dotplot_{condition}_FOV{fov_num}.png')
    fig.savefig(out, facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    fig.savefig(out.replace('.png', '.pdf'), facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)
    print(f'  Dual raw intensity dot plot -> {out}')


def make_dual_report_metric_dotplot(df, selection, condition, fov_num):
    set_report_style()
    post = df[df['timepoint'] == 'post'].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), facecolor='white')
    fig.suptitle('Prime Conversion Metrics - Single-Cell Dot Plots',
                 fontsize=25, fontweight='bold', y=0.98)
    rng = np.random.default_rng(45)
    configs = [
        (axes[0], 'green_loss_vs_pre_median', 'Green Loss', '(G_pre - G_post) / G_pre', GREEN_METRIC_COLOR),
        (axes[1], 'red_gain_initial_norm_vs_pre_median', 'Initial-Normalized Red Gain',
         '(R_post - R_pre) / (G_pre + R_pre)', RED_METRIC_COLOR),
    ]
    outlier_rows = []
    for ax, col, title, ylabel, color in configs:
        plot_df = post[post[col] >= 0].copy()
        bad = post[post[col] < 0].copy()
        if not bad.empty:
            bad['negative_metric'] = col
            outlier_rows.append(bad)
        vals = plot_df[col].dropna()
        ax.scatter(rng.normal(0, 0.045, len(vals)), vals,
                   s=52, color=color, edgecolors='white', linewidths=0.45, alpha=0.86, zorder=3)
        if len(vals):
            ax.hlines(vals.mean(), -0.16, 0.16, color=color, lw=4, alpha=0.62, zorder=4)
        target = plot_df[plot_df['cell_id'] == selection['post']]
        if not target.empty and pd.notna(target.iloc[0][col]):
            ax.scatter([0], [target.iloc[0][col]], s=112, color=color,
                       edgecolors=TARGET_DARK, linewidths=2.2, zorder=6)
        ax.set_xticks([0])
        ax.set_xticklabels(['Post-PC segmented cells'], rotation=0, ha='center')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=14)
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(bottom=0)
    if outlier_rows:
        pd.concat(outlier_rows, ignore_index=True).to_csv(
            os.path.join(RESULTS_DIR, f'dual_negative_metric_outliers_{condition}_FOV{fov_num}.csv'),
            index=False
        )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.78, wspace=0.30)
    out = os.path.join(FIG_DIR, f'dual_report_metrics_dotplot_{condition}_FOV{fov_num}.png')
    fig.savefig(out, facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    fig.savefig(out.replace('.png', '.pdf'), facecolor='white', dpi=300, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)
    print(f'  Dual metric dot plot -> {out}')


def make_dual_representative_panel(imgs, masks_by_tp, lims, selection, condition, fov_num):
    fig = plt.figure(figsize=(14, 10), facecolor='white', dpi=220)
    gs = gridspec.GridSpec(2, 3, figure=fig, left=0.05, right=0.98, top=0.90, bottom=0.08, wspace=0.08, hspace=0.18)
    fig.suptitle(f'Single-Cell Prime Conversion | {condition} FOV {fov_num}', fontsize=18, fontweight='bold')

    def merge(tp):
        g = np.clip((imgs[f'{tp}_green'] - lims[f'{tp}_green'][0]) / max(lims[f'{tp}_green'][1] - lims[f'{tp}_green'][0], 1e-9), 0, 1)
        r = np.clip((imgs[f'{tp}_red'] - lims[f'{tp}_red'][0]) / max(lims[f'{tp}_red'][1] - lims[f'{tp}_red'][0], 1e-9), 0, 1)
        rgb = np.zeros((*g.shape, 3), dtype=float)
        rgb[:, :, 0] = r; rgb[:, :, 1] = g
        return rgb

    for row, tp in enumerate(['pre', 'post']):
        panels = [
            (imgs[f'{tp}_green'], green_cmap, lims[f'{tp}_green'], f'{tp.title()} green', False),
            (imgs[f'{tp}_red'], red_cmap, lims[f'{tp}_red'], f'{tp.title()} red', False),
            (merge(tp), None, None, f'{tp.title()} merge', True),
        ]
        for col, (arr, cmap, lim, title, is_rgb) in enumerate(panels):
            ax = fig.add_subplot(gs[row, col])
            if is_rgb:
                ax.imshow(arr, origin='upper')
            else:
                ax.imshow(arr, cmap=cmap, vmin=lim[0], vmax=lim[1], origin='upper')
            label = selection[tp]
            prop = next((p for p in measure.regionprops(masks_by_tp[tp]) if p.label == label), None)
            if prop is not None:
                minr, minc, maxr, maxc = prop.bbox
                ax.add_patch(Rectangle((minc, minr), maxc - minc, maxr - minr,
                                       linewidth=1.7, edgecolor='red', facecolor='none'))
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.axis('off')
    out = os.path.join(FIG_DIR, f'dual_representative_panel_{condition}_FOV{fov_num}.png')
    fig.savefig(out, facecolor='white', dpi=300)
    fig.savefig(out.replace('.png', '.pdf'), facecolor='white', dpi=300)
    plt.close(fig)
    print(f'  Dual representative panel -> {out}')


def main():
    global MIN_CELL_AREA, MAX_CELL_AREA, WATERSHED_PEAK_DISTANCE, WATERSHED_THRESH_SCALE
    parser = argparse.ArgumentParser(description='Dual pre/post single-cell primed conversion analysis')
    parser.add_argument('--tif-dir', default='.\\fov2_max_tifs', help='Folder with trusted pre_g/pre_r/post_g/post_r max-projection TIFs')
    parser.add_argument('--fov', default=2, type=int, help='FOV number')
    parser.add_argument('--reseg', action='store_true', help='Force re-run segmentation')
    parser.add_argument('--seg-method', default='cellpose', choices=['auto', 'cellpose', 'watershed'])
    parser.add_argument('--paired-pre-mask', action='store_true',
                        help='Segment pre green only and apply the same pre mask to pre/post channels for paired cell changes')
    parser.add_argument('--peak-distance', default=WATERSHED_PEAK_DISTANCE, type=int)
    parser.add_argument('--min-cell-area', default=MIN_CELL_AREA, type=int)
    parser.add_argument('--max-cell-area', default=MAX_CELL_AREA, type=int)
    parser.add_argument('--threshold-scale', default=WATERSHED_THRESH_SCALE, type=float)
    args = parser.parse_args()

    MIN_CELL_AREA = args.min_cell_area
    MAX_CELL_AREA = args.max_cell_area
    WATERSHED_PEAK_DISTANCE = args.peak_distance
    WATERSHED_THRESH_SCALE = args.threshold_scale

    print('\n' + '=' * 60)
    print(' Dual Pre/Post Single-Cell Prime Conversion Analysis')
    print(f' TIF dir: {os.path.abspath(args.tif_dir)} | FOV: {args.fov}')
    print('=' * 60)

    imgs, condition = load_max_tifs(args.tif_dir)
    lims = default_lims_from_images(imgs)
    export_scaled_pngs_no_scale_bar(imgs, lims, condition, args.fov)

    if args.paired_pre_mask:
        print('\n[1/5] Segmenting pre green only for paired-mask analysis...')
        masks = get_masks(condition, args.fov, imgs['pre_green'], imgs['pre_gray'],
                          force_rerun=args.reseg, method=args.seg_method)

        print('\n[2/5] Select target cell on the pre-mask segmentation...')
        selector = CellSelector(imgs, masks, lims, condition, args.fov)
        target_label, excluded_labels = selector.run()

        print('\n[3/5] Extracting paired pre/post intensities using the same pre mask...')
        df = extract_all_cells(masks, imgs, target_label, excluded_labels)
        csv_path = os.path.join(RESULTS_DIR, f'single_cell_{condition}_FOV{args.fov}.csv')
        df.to_csv(csv_path, index=False)
        print(f'  {len(df)} rows -> {csv_path}')

        print('\n[4/5] Generating paired-mask figures...')
        export_segmentation_png(imgs, masks, lims, target_label, condition, args.fov)
        make_representative_panel(imgs, masks, lims, df, target_label, condition, args.fov)
        make_report_raw_intensity_dotplot(df, target_label, condition, args.fov)
        make_report_metric_dotplot(df, target_label, condition, args.fov)

        print('\n[5/5] Done.')
        print(f'  Target cell: {target_label}')
        print('  NOTE: post intensities were extracted from pre-mask coordinates, so XY shift can bias paired changes.')
        print('  Outputs: figures/, pngs/, results/')
        return

    print('\n[1/5] Segmenting pre and post separately...')
    masks_by_tp = {
        'pre': get_masks(f'{condition}_pre', args.fov, imgs['pre_green'], imgs['pre_gray'], force_rerun=args.reseg, method=args.seg_method),
        'post': get_masks(f'{condition}_post', args.fov, imgs['post_green'], imgs['post_gray'], force_rerun=args.reseg, method=args.seg_method),
    }

    print('\n[2/5] Select target cells separately in pre and post...')
    selector = DualCellSelector(imgs, masks_by_tp, lims, condition, args.fov)
    selection, excluded = selector.run()

    print('\n[3/5] Extracting separate pre/post cell intensities...')
    df = extract_dual_timepoint_cells(masks_by_tp, imgs, selection, excluded, condition, args.fov)
    csv_path = os.path.join(RESULTS_DIR, f'dual_single_cell_{condition}_FOV{args.fov}.csv')
    df.to_csv(csv_path, index=False)
    print(f'  {len(df)} rows -> {csv_path}')

    print('\n[4/5] Generating dual-mask figures...')
    make_dual_representative_panel(imgs, masks_by_tp, lims, selection, condition, args.fov)
    make_dual_report_raw_intensity_dotplot(df, selection, condition, args.fov)
    make_dual_report_metric_dotplot(df, selection, condition, args.fov)

    print('\n[5/5] Done.')
    print(f'  Pre target cell: {selection["pre"]}')
    print(f'  Post target cell: {selection["post"]}')
    print('  Outputs: figures/, pngs/, results/')


if __name__ == '__main__':
    main()
