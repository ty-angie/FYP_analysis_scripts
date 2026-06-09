# ══════════════════════════════════════════════════════════════════════════════
# make_figures_new.py
# Style: thesis-quality, inspired by GraphPad Prism
#   - Filled bars with matching dot colour
#   - SD error bars (not SEM) — appropriate for thesis
#   - Horizontal dashed gridlines
#   - Individual FOV dots scattered on bars
#   - Bracket + stars for significance
#   - No lines connecting pre/post dots
#   - Green bars for green channel, red bars for red channel
#   - Compact, clean axes
# Data unit: FOV mean (n=5 per condition)
# ══════════════════════════════════════════════════════════════════════════════

import os, re, sys
import numpy as np
import pandas as pd
import matplotlib
if 'matplotlib.pyplot' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
from scipy import stats

# ── Theme ─────────────────────────────────────────────────────────────────────
PRISM = {
    'font.family':        'Arial',
    'font.size':          11,
    'text.color':         'black',
    'axes.labelcolor':    'black',
    'axes.edgecolor':     'black',
    'axes.facecolor':     'white',
    'axes.linewidth':     1.2,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.titlesize':     12,
    'axes.titleweight':   'bold',
    'axes.titlepad':      10,
    'axes.labelsize':     11,
    'axes.labelpad':      6,
    'axes.grid':          True,
    'axes.grid.axis':     'y',
    'grid.linestyle':     '--',
    'grid.linewidth':     0.6,
    'grid.alpha':         0.5,
    'grid.color':         '#bbbbbb',
    'xtick.major.width':  1.2,
    'ytick.major.width':  1.2,
    'xtick.major.size':   4,
    'ytick.major.size':   4,
    'xtick.direction':    'out',
    'ytick.direction':    'out',
    'xtick.color':        'black',
    'ytick.color':        'black',
    'figure.facecolor':   'white',
    'figure.edgecolor':   'white',
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'savefig.facecolor':  'white',
    'savefig.edgecolor':  'white',
    'savefig.transparent': False,
    'legend.labelcolor':  'black',
}

# Wong colorblind-safe palette
GREEN_PRE  = '#88CCEE'   # light blue  — pre green channel
GREEN_POST = '#0077BB'   # dark blue   — post green channel
RED_PRE    = '#EE9944'   # light orange — pre red channel
RED_POST   = '#994411'   # dark orange-red — post red channel

DOT_COLOR   = '#1a1a1a'   # dark dots on bars (like Image 2)
BAR_WIDTH   = 0.30
GROUP_GAP   = 0.85        # centre-to-centre spacing between conditions

COND_PALETTE = [
    '#2c7bb6', '#d7191c', '#1a9641', '#fdae61',
    '#7b2d8b', '#f46d43', '#3288bd', '#abdda4', '#e6f598',
]
MARKERS = ['o', 's', '^', 'D', 'v', 'P', '*', 'X', 'h']


def sig_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'


def parse_condition_label(cond):
    m_int = re.search(r'(\d+)p?c?t', cond, re.I) or re.search(r'^(\d+)', cond)
    m_dur = re.search(r'(\d+)min', cond, re.I)
    intensity = int(m_int.group(1)) if m_int else None
    duration  = int(m_dur.group(1)) if m_dur else None
    return intensity, duration


def fov_means(df):
    return (df.groupby(['condition', 'fov'])
              .agg(pre_green  =('pre_green',   'mean'),
                   post_green =('post_green',  'mean'),
                   pre_red    =('pre_red',     'mean'),
                   post_red   =('post_red',    'mean'),
                   PCR        =('PCR',         'mean'),
                   delta_green=('delta_green', 'mean'),
                   delta_red  =('delta_red',   'mean'),
                   RG_ratio   =('RG_ratio',    'mean'),
                   n_cells    =('cell_id',     'count'))
              .reset_index())


def _bar(ax, x, vals, color, bar_width, use_sd=True):
    """Draw one bar: filled, SD error bar, scattered dots."""
    m = vals.mean()
    e = vals.std(ddof=1) if use_sd else vals.std(ddof=1) / np.sqrt(len(vals))

    # Filled bar, slight transparency
    ax.bar(x, m, bar_width,
           color=color, alpha=0.80,
           edgecolor='white', linewidth=0.5,
           zorder=3)

    # SD error bar — thin line, no cap fill
    ax.errorbar(x, m, yerr=e, fmt='none',
                color='#333333', lw=1.4,
                capsize=4, capthick=1.4, zorder=5)

    # Individual dots — jittered, dark
    rng = np.random.default_rng(seed=42)
    jitter = rng.uniform(-bar_width * 0.35, bar_width * 0.35, len(vals))
    ax.scatter(x + jitter, vals,
               color=DOT_COLOR, s=22, zorder=6,
               edgecolors='none', linewidths=0)

    return m, e


def _significance_bracket(ax, x1, x2, vals1, vals2, ymax_data):
    """Draw bracket + stars above two bars."""
    if len(vals1) == len(vals2):
        _, p = stats.ttest_rel(vals1, vals2)
    else:
        _, p = stats.ttest_ind(vals1, vals2)
    stars = sig_stars(p)

    y = ymax_data * 1.10
    h = ymax_data * 0.03
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            color='black', lw=1.1)
    ax.text((x1 + x2) / 2, y + h * 1.1, stars,
            ha='center', va='bottom', fontsize=10, color='black')
    return y + h * 3.5   # return new headroom


def _finalise_ax(ax, xticks, xlabels, ylabel, title, ymax):
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.set_ylim(0, ymax * 1.25)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=3))
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['left'].set_linewidth(1.2)
    ax.tick_params(axis='both', length=4, width=1.2)
    ax.set_axisbelow(True)   # grid behind bars


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def make_figures(df, out_dir):
    plt.style.use('default')
    plt.rcParams.update(PRISM)
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor']   = 'white'
    os.makedirs(out_dir, exist_ok=True)

    fov_df     = fov_means(df)
    conditions = sorted(df['condition'].unique())
    cond_colors = {c: COND_PALETTE[i % len(COND_PALETTE)]
                   for i, c in enumerate(conditions)}

    # ══════════════════════════════════════════════════════════════════════
    # FIG 1 — Raw intensities: pre vs post green  +  pre vs post red
    # ══════════════════════════════════════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), facecolor='white')
    fig.patch.set_facecolor('white')
    fig.suptitle('Raw Channel Intensities — Pre vs Post Photoconversion',
                 fontsize=13, fontweight='bold', y=1.02)

    for ax, pre_col, post_col, c_pre, c_post, ylabel, title, leg_pre, leg_post in [
        (ax1, 'pre_green', 'post_green',
         GREEN_PRE, GREEN_POST,
         'Mean intensity (BG-subtracted a.u.)', 'Green channel',
         'Pre-PC (green)', 'Post-PC (green)'),
        (ax2, 'pre_red', 'post_red',
         RED_PRE, RED_POST,
         'Mean intensity (BG-subtracted a.u.)', 'Red channel',
         'Pre-PC (red)', 'Post-PC (red)'),
    ]:
        all_ymax = 0
        xticks, xlabels = [], []

        for ci, cond in enumerate(conditions):
            sub   = fov_df[fov_df['condition'] == cond]
            xc    = ci * GROUP_GAP
            x_pre  = xc - BAR_WIDTH / 2 - 0.03
            x_post = xc + BAR_WIDTH / 2 + 0.03

            v_pre  = sub[pre_col].dropna().values
            v_post = sub[post_col].dropna().values
            if len(v_pre) == 0: continue

            m_pre,  e_pre  = _bar(ax, x_pre,  v_pre,  c_pre,  BAR_WIDTH)
            m_post, e_post = _bar(ax, x_post, v_post, c_post, BAR_WIDTH)

            ymax_here = max(v_pre.max(), v_post.max())
            all_ymax  = max(all_ymax, ymax_here)

            _significance_bracket(ax, x_pre, x_post, v_pre, v_post, ymax_here)

            xticks.append(xc)
            xlabels.append(cond)

        # legend patches
        leg_handles = [
            mlines.Line2D([], [], color=c_pre,  marker='s', markersize=9,
                          linestyle='None', label=leg_pre),
            mlines.Line2D([], [], color=c_post, marker='s', markersize=9,
                          linestyle='None', label=leg_post),
        ]
        leg = ax.legend(handles=leg_handles, frameon=False, fontsize=9,
                        loc='lower center', bbox_to_anchor=(0.5, 1.13),
                        ncol=2, labelcolor='black')
        for text in leg.get_texts():
            text.set_color('black')

        _finalise_ax(ax, xticks, xlabels, ylabel, title, all_ymax)

    plt.tight_layout()
    _save(fig, out_dir, 'fig1_raw_intensities')

    # ══════════════════════════════════════════════════════════════════════
    # FIG 2 — Conversion metrics: ΔGreen + ΔRed + PCR
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Photoconversion Metrics (FOV means ± SD, n=5)',
                 fontsize=13, fontweight='bold', y=1.02)

    metric_cfg = [
        ('delta_green', 'ΔGreen (fractional decrease)', 'Green channel loss',   GREEN_POST),
        ('delta_red',   'ΔRed (fractional increase)',   'Red channel gain',     RED_POST),
        ('PCR',         'PCR = post-red/(post-red+post-green)', 'Photoconversion Ratio (PCR)', None),
    ]

    for ax, (col, ylabel, title, fixed_color) in zip(axes, metric_cfg):
        all_ymax = 0
        xticks, xlabels = [], []
        for ci, cond in enumerate(conditions):
            sub  = fov_df[fov_df['condition'] == cond]
            xc   = ci * GROUP_GAP
            vals = sub[col].dropna().values
            if len(vals) == 0: continue
            color = fixed_color if fixed_color else cond_colors[cond]
            _bar(ax, xc, vals, color, BAR_WIDTH * 1.5)
            all_ymax = max(all_ymax, vals.max())
            xticks.append(xc); xlabels.append(cond)

        _finalise_ax(ax, xticks, xlabels, ylabel, title, all_ymax)

    plt.tight_layout()
    _save(fig, out_dir, 'fig2_conversion_metrics')

    # ══════════════════════════════════════════════════════════════════════
    # FIG 3 — Scatter: ΔRed vs ΔGreen (conversion vs bleaching diagnostic)
    # ══════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(8.4, 5.5), facecolor='white')
    fig.patch.set_facecolor('white')
    ax.set_title('Conversion vs Bleaching  (ΔRed vs ΔGreen)',
                 fontsize=12, fontweight='bold')

    for ci, cond in enumerate(conditions):
        sub = fov_df[fov_df['condition'] == cond].dropna(
            subset=['delta_green', 'delta_red'])
        ax.scatter(sub['delta_green'], sub['delta_red'],
                   color=cond_colors[cond],
                   marker=MARKERS[ci % len(MARKERS)],
                   s=60, lw=0.8, edgecolors='white',
                   label=cond, zorder=4)

    ax.axhline(0, color='#aaaaaa', lw=0.8, ls='--', zorder=1)
    ax.axvline(0, color='#aaaaaa', lw=0.8, ls='--', zorder=1)
    ax.set_xlabel('ΔGreen (fractional loss)', fontsize=11)
    ax.set_ylabel('ΔRed (fractional gain)',   fontsize=11)
    leg = ax.legend(fontsize=9, frameon=False, title='Condition',
                    title_fontsize=9, labelcolor='black',
                    loc='upper left', bbox_to_anchor=(1.02, 1.0))
    leg.get_title().set_color('black')
    for text in leg.get_texts():
        text.set_color('black')
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['left'].set_linewidth(1.2)
    ax.tick_params(axis='both', length=4, width=1.2)
    ax.set_axisbelow(True)
    plt.tight_layout()
    _save(fig, out_dir, 'fig3_scatter_dred_vs_dgreen')

    # ══════════════════════════════════════════════════════════════════════
    # FIG 4 — Line plots (≥2 parseable conditions)
    # ══════════════════════════════════════════════════════════════════════
    cond_meta = []
    for cond in conditions:
        intensity, duration = parse_condition_label(cond)
        if intensity is not None and duration is not None:
            cond_meta.append((cond, intensity, duration))

    if len(cond_meta) >= 2:
        meta_df     = pd.DataFrame(cond_meta,
                                   columns=['condition', 'intensity', 'duration'])
        intensities = sorted(meta_df['intensity'].unique())
        int_colors  = plt.cm.plasma(np.linspace(0.15, 0.8, len(intensities)))

        fig, ax = plt.subplots(figsize=(6.8, 5), facecolor='white')
        fig.patch.set_facecolor('white')
        ax.set_title('Post-red fraction vs Duration by 488 nm Intensity',
                     fontsize=12, fontweight='bold')

        for ii, intens in enumerate(intensities):
            rows = meta_df[meta_df['intensity'] == intens].sort_values('duration')
            xs, ys, errs = [], [], []
            for _, row in rows.iterrows():
                sub = fov_df[fov_df['condition'] == row['condition']]['PCR'].dropna()
                xs.append(row['duration'])
                ys.append(sub.mean())
                errs.append(sub.std(ddof=1) if len(sub) > 1 else 0)
            xs = np.array(xs); ys = np.array(ys); errs = np.array(errs)
            col = int_colors[ii]
            ax.plot(xs, ys, '-o', color=col, lw=2.2, ms=7,
                    label=f'{intens}% 488 nm', zorder=4)
            ax.fill_between(xs, ys - errs, ys + errs, color=col, alpha=0.15)
            ax.errorbar(xs, ys, yerr=errs, fmt='none',
                        color=col, lw=1.3, capsize=4, capthick=1.3)

        ax.set_xlabel('PC Duration (min)', fontsize=11)
        ax.set_ylabel('Post-red fraction', fontsize=11)
        ax.set_xticks(sorted(meta_df['duration'].unique()))
        leg = ax.legend(fontsize=9, frameon=False, title='Intensity',
                        title_fontsize=9, labelcolor='black')
        leg.get_title().set_color('black')
        for text in leg.get_texts():
            text.set_color('black')
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.spines['bottom'].set_linewidth(1.2)
        ax.spines['left'].set_linewidth(1.2)
        ax.tick_params(axis='both', length=4, width=1.2)

        plt.tight_layout()
        _save(fig, out_dir, 'fig4_line_plots')

    # ══════════════════════════════════════════════════════════════════════
    # FIG 5 — Heatmaps (≥4 parseable conditions)
    # ══════════════════════════════════════════════════════════════════════
    if len(cond_meta) >= 4:
        meta_df = pd.DataFrame(cond_meta,
                               columns=['condition', 'intensity', 'duration'])
        heatmap_cfg = [
            ('PCR', 'Photoconversion Ratio (PCR)', 'PCR', 'YlOrRd'),
            ('delta_green', 'Green Loss', 'ΔGreen', 'Greens'),
            ('delta_red', 'Red Gain', 'ΔRed', 'OrRd'),
        ]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor='white')
        fig.patch.set_facecolor('white')
        fig.suptitle('Prime Conversion Metrics — Intensity × Duration',
                     fontsize=13, fontweight='bold', y=1.04)

        for ax, (metric, title, cbar_label, cmap) in zip(axes, heatmap_cfg):
            meta_df[f'{metric}_mean'] = meta_df['condition'].map(
                lambda c: fov_df[fov_df['condition'] == c][metric].mean())
            meta_df[f'{metric}_sem'] = meta_df['condition'].map(
                lambda c: fov_df[fov_df['condition'] == c][metric].sem())
            hm = meta_df.pivot(index='intensity', columns='duration',
                               values=f'{metric}_mean').sort_index(ascending=False)
            se = meta_df.pivot(index='intensity', columns='duration',
                               values=f'{metric}_sem').reindex(hm.index)
            vmax = np.nanmax(hm.values) * 1.15
            im = ax.imshow(hm.values, cmap=cmap, aspect='auto',
                           vmin=0, vmax=vmax if np.isfinite(vmax) and vmax > 0 else 1)
            ax.set_xticks(range(len(hm.columns)))
            ax.set_xticklabels([f'{d} min' for d in hm.columns], fontsize=10)
            ax.set_yticks(range(len(hm.index)))
            ax.set_yticklabels([f'{i}%' for i in hm.index], fontsize=10)
            ax.set_xlabel('PC Duration', fontsize=11)
            ax.set_ylabel('488 nm Intensity' if ax is axes[0] else '', fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(False)
            for i in range(hm.shape[0]):
                for j in range(hm.shape[1]):
                    val = hm.values[i, j]
                    err = se.values[i, j]
                    if not np.isnan(val):
                        txt = f'{val:.2f}\n±{err:.2f}' if not np.isnan(err) else f'{val:.2f}'
                        ax.text(j, i, txt, ha='center', va='center',
                                fontsize=8.5, fontweight='bold', color='black')
            cb = plt.colorbar(im, ax=ax, label=cbar_label, shrink=0.78, pad=0.02)
            cb.ax.yaxis.label.set_color('black')
            cb.ax.tick_params(colors='black')
        plt.tight_layout()
        _save(fig, out_dir, 'fig5_heatmap_pcr')

    print(f'\nAll figures saved to: {out_dir}')


def _save(fig, out_dir, name):
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(out_dir, f'{name}.{ext}'),
                    facecolor='white', edgecolor='white', transparent=False)
    plt.close(fig)
    print(f'  Saved: {name}')
