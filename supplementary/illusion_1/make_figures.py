"""Illusion 1 SI figures from the committed data in data/.

    cd illusion_1 && uv run --with pandas python ../supplementary/illusion_1/make_figures.py

Writes to figures/:
  SI_I1_ablation_onoff.{png,pdf}   interconnection on vs removed at the 16 Exp. 1A outline levels
                                   (data/ablation.csv)
  SI_I1_percept_map.{png,pdf}      percept type over r_s x g_c (data/percept_map.csv) + F4 / S8 / M8
                                   example percepts (default, Fig. 3b row 4, Fig. 3b row 3)
  SI_I1_graded_profile.{png,pdf}   color covariance vs outline rotation along g_c at r_s = 2.5
                                   (data/graded_profile.csv)
The three example percepts are re-run here (a few seconds each), and their category and covariance
are checked against data/percept_map.csv.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from common import DATA, HERE, ROTATIONS, RUNS, SIZES, classify, percept_bgr, run_model  # noqa: E402

FIG = HERE / 'figures'
C_AE = 7750  # main.py: cov > 7750 -> no aftereffect
C_ON, C_OFF, C_GRID = '#2a78d6', '#eb6834', '#9a9993'
INK, INK2 = '#0b0b0b', '#52514e'
CATS = ['filled4', 'single8', 'multi8', 'none', 'other']
LABEL = {'filled4': 'F4: filled four-pointed star', 'single8': 'S8: eight-pointed single-colored star',
         'multi8': 'M8: eight-pointed multi-colored star', 'none': 'No aftereffect'}
CAT_ABBR = {'filled4': 'F4', 'single8': 'S8', 'multi8': 'M8', 'none': '-', 'other': '?'}
CAT_COLOR = {'filled4': '#2a78d6', 'single8': '#1baf7a', 'multi8': '#eb6834',
             'none': '#d9d8d4', 'other': '#4a3aa7'}
# (label, shape_process_noise, color_process_noise_gain); all at outline rotation 0, size 1
EXAMPLES = [('default', 2.5, 1.0), ('Fig. 3b row 4', 0.5, 1.0), ('Fig. 3b row 3', 0.5, 0.03)]

# Figures are drawn at their final width in the SI, so that all text is set at the caption size (8 pt)
TEXTWIDTH = 170 / 25.4  # in; A4 with 2 cm margins
FS, FS_PANEL = 8, 12
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS,
                     'ytick.labelsize': FS, 'legend.fontsize': FS, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})


def load(name):
    df = pd.read_csv(DATA / name)
    if 'category' in df:
        df['pcat'] = df['category'].map(lambda c: 'other' if str(c).startswith('other') else c)
    return df


def panel_letter(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, ha='right', va='bottom', fontsize=FS_PANEL, weight='bold',
            color=INK)


def save(fig, stem):
    # no bbox cropping: the PDF width must equal the width it is included at
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f'{stem}.png', dpi=200)
    fig.savefig(FIG / f'{stem}.pdf')
    plt.close(fig)


def draw(ax, d, color, label):
    """One strategy along one outline condition: covariance line, filled marker = aftereffect reported."""
    lv = list(ROTATIONS if d.condition.iloc[0] == 'rotation' else SIZES)
    d = d.sort_values('level')
    x = [lv.index(v) for v in d.level]
    cov, b = d['cov'].values, d.flag.values
    ax.plot(x, cov, '-', color=color, lw=2, label=label, zorder=3)
    ax.scatter([xi for xi, bi in zip(x, b) if bi == 1], cov[b == 1], s=25, color=color, zorder=4,
               edgecolor='white', linewidth=1)
    ax.scatter([xi for xi, bi in zip(x, b) if bi != 1], cov[b != 1], s=25, facecolor='white',
               edgecolor=color, linewidth=1.5, zorder=4)


def fig_ablation(da):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9), sharey=True, layout='constrained')
    for ax, cond in zip(axes, ['rotation', 'size']):
        for strategy, color, label in [('default', C_ON, 'With interconnection'),
                                       ('nointeraction', C_OFF, 'Without interconnection')]:
            draw(ax, da[(da.strategy == strategy) & (da.condition == cond)], color, label)
        ax.set_yscale('log')
        ax.axhline(C_AE, color=C_GRID, lw=1, ls='--', zorder=1)
        ax.set_xticks(range(len(ROTATIONS)))
        ax.grid(axis='y', color='#e5e4df', lw=0.6, zorder=0)
    axes[0].set_xticklabels([f'{v:g}' for v in ROTATIONS])
    axes[1].set_xticklabels([f'{v:.2f}'.rstrip('0').rstrip('.') for v in SIZES])
    axes[0].set_xlabel('Outline rotation (deg)')
    axes[1].set_xlabel('Outline size (times the area)')
    axes[0].set_ylabel(r'Color uncertainty $\bar{c}$')
    h, l = axes[0].get_legend_handles_labels()
    h.append(matplotlib.lines.Line2D([], [], color=C_GRID, lw=1, ls='--'))
    l.append(r'Threshold $c_\mathrm{AE}$')
    fig.legend(h, l, loc='outside upper center', ncol=3, frameon=False)
    save(fig, 'SI_I1_ablation_onoff')


def example_runs(dm):
    out = []
    for lab, s, g in EXAMPLES:
        m = run_model(RUNS / f'example_s{s:g}_g{g:g}', 0, 1.0, {'shape_process_noise': s, 'color_process_noise_gain': g})
        c = classify(m)
        ref = dm[np.isclose(dm.shape_process_noise, s) & np.isclose(dm.color_process_noise_gain, g)].iloc[0]
        assert c['category'] == ref.category and np.isclose(c['cov'], ref['cov']), \
            f'{lab}: re-run gives {c["category"]} / {c["cov"]}, percept_map.csv has {ref.category} / {ref["cov"]}'
        out.append((lab, s, g, ref.pcat, percept_bgr(m)))
    return out


def fig_percept_map(dm):
    S = sorted(dm.shape_process_noise.unique())
    G = sorted(dm.color_process_noise_gain.unique())
    ex = example_runs(dm)
    fig = plt.figure(figsize=(TEXTWIDTH, 4.3), layout='constrained')
    gs = fig.add_gridspec(len(ex), 2, width_ratios=[1, 0.3])
    ax = fig.add_subplot(gs[:, 0])
    M = np.full((len(S), len(G)), np.nan)
    for i, s in enumerate(S):
        for j, g in enumerate(G):
            r0 = dm[np.isclose(dm.shape_process_noise, s) & np.isclose(dm.color_process_noise_gain, g)].iloc[0]
            M[i, j] = CATS.index(r0.pcat)
            ax.text(j, i, CAT_ABBR[r0.pcat], ha='center', va='center', fontsize=FS - 1,
                    color='white' if r0.pcat != 'none' else INK2)
    ax.imshow(M, cmap=ListedColormap([CAT_COLOR[c] for c in CATS]), vmin=-0.5, vmax=len(CATS) - 0.5,
              origin='lower', aspect='auto')
    for k, (lab, s, g, _, _) in enumerate(ex):
        j, i = G.index(g), S.index(s)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.8))
        ax.text(j + 0.42, i + 0.42, 'bcd'[k], ha='right', va='top', fontsize=FS - 1, color='white', weight='bold')
    ax.set_xticks(range(len(G))); ax.set_xticklabels([f'{g:g}' for g in G])
    ax.set_yticks(range(len(S))); ax.set_yticklabels([f'{s:g}' for s in S])
    ax.set_xlabel('Color process-noise gain $g_c$ (default 1)')
    ax.set_ylabel('Shape process noise $r_s$ (default 2.5)')
    panel_letter(ax, 'a', x=-0.1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for k, (lab, s, g, cat, img) in enumerate(ex):
        a = fig.add_subplot(gs[k, 1])
        a.imshow(img[60:-60, 60:-60, ::-1])
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color(CAT_COLOR[cat]); sp.set_linewidth(3)
        a.set_xlabel(f'{lab[0].upper() + lab[1:]}\n$r_s$ = {s:g}, $g_c$ = {g:g}', color=INK, labelpad=2)
        panel_letter(a, 'bcd'[k])
    fig.legend(handles=[matplotlib.patches.Patch(color=CAT_COLOR[c], label=LABEL[c]) for c in CATS[:4]],
               loc='outside upper center', ncol=2, frameon=False)
    save(fig, 'SI_I1_percept_map')


def fig_graded(dg):
    gains = sorted(dg.color_process_noise_gain.unique(), reverse=True)
    cm = plt.get_cmap('Purples')
    x = np.arange(len(ROTATIONS))
    fig, ax = plt.subplots(figsize=(0.6 * TEXTWIDTH, 3.3), layout='constrained')
    for k, g in enumerate(gains):
        d = dg[np.isclose(dg.color_process_noise_gain, g)].sort_values('rotation')
        ax.plot(x, d['cov'].values, '-o', ms=3, lw=1.4, color=cm(0.35 + 0.65 * k / (len(gains) - 1)))
        ax.text(len(x) - 0.85, d['cov'].values[-1], f'$g_c$ = {g:g}', va='center', color=INK2,
                bbox=dict(fc='white', ec='none', pad=0.3))
    ax.hlines(C_AE, -0.3, len(x) - 0.75, color=INK2, ls=':', lw=0.9)
    ax.text(0, C_AE * 1.12, r'Threshold $c_\mathrm{AE}$', color=INK2)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels([f'{r:g}' for r in ROTATIONS])
    ax.set_xlim(-0.3, len(x) + 0.7)
    ax.set_xlabel('Outline rotation (deg)')
    ax.set_ylabel(r'Color uncertainty $\bar{c}$')
    save(fig, 'SI_I1_graded_profile')


if __name__ == '__main__':
    fig_ablation(load('ablation.csv'))
    fig_percept_map(load('percept_map.csv'))
    fig_graded(load('graded_profile.csv'))
