"""Shared code for the Illusion 1 SI runners: Exp. 1A test outlines, one model run, percept readout.

Protocol of every run (as in illusion_1/misc/preliminary_query_model_sensitivity_rotation_and_size.ipynb):
    run_sequence = init_stimulus, 4, outline_1, 4, outline_2, 4   (12 frames)
    init_stimulus = illusion_1/input_stimuli/initial_stimulus_original.PNG
    outline_1     = the '+' star outline, unmodified
    outline_2     = the 'x' star outline, rotated or resized to one Exp. 1A level
    readout       = final frame (index 11)
`size` is an AREA factor (the template is scaled by sqrt(size) per side).
"""
import configparser
import contextlib
import csv
import io
import os
import pathlib
import runpy
import sys

import cv2
import numpy as np
import scipy.ndimage

HERE = pathlib.Path(__file__).resolve().parent
ILL1 = HERE.parents[1] / 'illusion_1'
DATA = HERE / 'data'
RUNS = HERE / 'runs'   # raw model output (gitignored)

# Exp. 1A levels (manuscript Methods, "Illusion 1: Experiment 1A", Stimuli)
ROTATIONS = [0, 0.5, 1, 2, 4, 8, 16, 24]  # deg
SIZES = [1, 1.0274, 1.0488, 1.0954, 1.1832, 1.3416, 1.6125, 1.9494]  # x area
# (condition, level, rotation deg, area factor); rotation 0 and size 1 are the same stimulus
LEVELS = [('rotation', r, r, 1.0) for r in ROTATIONS] + [('size', s, 0.0, s) for s in SIZES]

RUN_SEQUENCE = 'init_stimulus, 4, outline_1, 4, outline_2, 4'

# Percept classification (see classify). Thresholds as in illusion_1/main.py.
SHAPE_CONF_THRESH = 0.75
COLOR_CONF_THRESH = 20
SAT_VISIBLE = 10  # saturation (0..255) below which a pixel of the color estimate counts as colorless
# Hue of the two adapting colors in the model's color state (OpenCV hue 0..179, used by the model
# as if 0..255): reddish RGB(226,163,163) and cyan RGB(116,190,183)
HUE_RED, HUE_CYAN = 0.0, 87.0


def generate_image(rot_angle, size_change, template):
    """generate_image() of the notebook named above: template outline rotated/resized onto the blank."""
    img_template = cv2.imread(str(ILL1 / 'star_templates' / template))
    assert 0.5 <= size_change <= 2.0
    f = np.sqrt(size_change)
    size = (int(img_template.shape[0] * f), int(img_template.shape[1] * f))
    img_sca = cv2.resize(img_template, size, interpolation=cv2.INTER_LINEAR)
    img_rot = scipy.ndimage.rotate(img_sca, rot_angle, cval=241)
    img_ret = cv2.imread(str(ILL1 / 'input_stimuli' / 'blank.PNG'))
    img_ret[
        img_ret.shape[0] // 2 - img_rot.shape[0] // 2:img_ret.shape[0] // 2 + img_rot.shape[0] // 2,
        img_ret.shape[1] // 2 - img_rot.shape[1] // 2:img_ret.shape[1] // 2 + img_rot.shape[1] // 2,
        :] = img_rot[:(img_rot.shape[0] // 2) * 2, :(img_rot.shape[1] // 2) * 2, :]
    return img_ret


def outline_paths(rot, size):
    d = RUNS / '_stimuli'
    d.mkdir(parents=True, exist_ok=True)
    o1 = d / 'outline_1_plusstar.PNG'
    if not o1.exists():
        cv2.imwrite(str(o1), generate_image(0, 1.0, 'plusstar_outline.PNG'))
    o2 = d / f'outline_2_rot{rot:g}_size{size:g}.PNG'
    if not o2.exists():
        cv2.imwrite(str(o2), generate_image(rot, size, 'crossstar_outline.PNG'))
    return o1, o2


def run_model(run_dir, rot, size, params=None, strategy='default'):
    """Run illusion_1/main.py in-process on one Exp. 1A level; return its final-frame state.

    params: [ModelParameters] keys (shape_process_noise, color_process_noise_gain).
    Running in-process reuses the JAX compilation between runs; the results are the same as
    `python main.py -c <config> -n -x`. The returned dict is main.py's module namespace after
    the last frame.
    """
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    o1, o2 = outline_paths(rot, size)
    cfg = configparser.ConfigParser()
    cfg['Paths'] = {'images_dir': 'input_stimuli', 'run_dir': str(run_dir.parent)}
    cfg['ImageFiles'] = {'init_stimulus': str(ILL1 / 'input_stimuli' / 'initial_stimulus_original.PNG'),
                         'outline_1': str(o1), 'outline_2': str(o2)}
    cfg['ExecParameters'] = {'run_sequence': RUN_SEQUENCE, 'strategy': strategy, 'run_name': str(run_dir)}
    if params:
        cfg['ModelParameters'] = {k: repr(float(v)) for k, v in params.items()}
    ini = run_dir / 'run.ini'
    with open(ini, 'w') as f:
        cfg.write(f)

    old_argv, old_cwd = sys.argv, os.getcwd()
    sys.argv = ['main.py', '-c', str(ini), '-n', '-x']
    os.chdir(ILL1)
    if str(ILL1) not in sys.path:
        sys.path.insert(0, str(ILL1))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(str(ILL1 / 'main.py'), run_name='__main__')
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)


def circ_dist(h, c):
    d = np.abs(h.astype(float) - c) % 256
    return np.minimum(d, 256 - d)


def classify(m):
    """Percept category of the final frame of a run (m = return value of run_model).

    mask_shapes : shape estimators whose covariance norm is below SHAPE_CONF_THRESH (they make up
                  the percept mask); pointed = 8 if both '+' and 'x' stars are in it, 4 if one, 0 if none.
    branch      : 'direct' (weighted color covariance in the mask < COLOR_CONF_THRESH: the color
                  estimates are shown as they are) or 'averaged' (one weighted-mean color fills the mask).
    flag        : the model's aftereffect readout (after_effect_results.txt; 0 if covariance > 7750).
    category:
      none         mask empty; or 'averaged' with flag 0; or 'direct' with < 5 % of mask pixels colored
      multi8 (M8)  'direct', 8-pointed mask, both adapting hues present (>= 5 % of mask pixels each,
                   within 20 hue units, with visible saturation)
      single8 (S8) 'averaged', flag 1, 8-pointed mask
      filled4 (F4) 'averaged', flag 1, 4-pointed mask
      other:<desc> anything else
    """
    in_mask = sorted({n for n, p in zip(m['shape_names'], m['shape_props']) if p[1] < SHAPE_CONF_THRESH})
    pointed = 8 if set(in_mask) >= {'plusstar', 'crossstar'} else (4 if in_mask else 0)
    cov = m['weighted_avg_cov_within_shape']
    branch = 'direct' if cov < COLOR_CONF_THRESH else 'averaged'
    flag = int(m['current_image_aftereffect_result'])
    mask = m['final_shape_mask'] > 0
    hue = m['color_module_img'][..., 0][mask]
    sat = m['color_module_img'][..., 1][mask]
    n = max(mask.sum(), 1)
    vis = sat >= SAT_VISIBLE
    frac_vis = vis.sum() / n
    frac_red = (vis & (circ_dist(hue, HUE_RED) <= 20)).sum() / n
    frac_cyan = (vis & (circ_dist(hue, HUE_CYAN) <= 20)).sum() / n
    if pointed == 0:
        cat = 'none'
    elif branch == 'averaged':
        cat = 'none' if flag != 1 else ('single8' if pointed == 8 else 'filled4')
    elif frac_vis < 0.05:
        cat = 'none'
    elif pointed == 8 and frac_red >= 0.05 and frac_cyan >= 0.05:
        cat = 'multi8'
    else:
        cat = f'other:direct{pointed}'
    return dict(category=cat, flag=flag, cov=np.nan if np.ma.is_masked(cov) else float(cov),
                branch=branch, mask_shapes='+'.join(in_mask), pointed=pointed,
                frac_vis=round(float(frac_vis), 3), frac_red=round(float(frac_red), 3),
                frac_cyan=round(float(frac_cyan), 3))


def percept_bgr(m):
    """Final-frame percept as a BGR image (as main.py draws it)."""
    return cv2.cvtColor(m['percept_img'], cv2.COLOR_HSV2BGR)


def write_csv(name, rows):
    DATA.mkdir(exist_ok=True)
    with open(DATA / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows -> {DATA / name}')
