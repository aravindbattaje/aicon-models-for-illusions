"""SI: Illusion 2 ablation of the central motion-luminance interconnection.

Coherent motion = pure rotation; incoherent motion = pure 1D ping-pong with its speed matched to the
rotation speed at the mean spawn radius (as in illusion_2/dump_experiments_data_rotation_and_pingpong.py).
Speeds 0-240 deg/s, flicker 0.75 and 1.55 Hz (model units), 3 independent stimuli each. Both
settings run on the same stimulus, so differences between settings are paired:

    default  published model
    lum_off  lum_from_motion_enabled = False: luminance-side update through the central
             interconnection removed

    cd illusion_2 && uv run python ../supplementary/illusion_2/run_central_ablation.py [--worker I --n-workers N]

Appends to runs/central_ablation_w<worker>.csv (or --out-csv); rows already present are skipped, so an
interrupted run can be resumed. The committed data are data/central_ablation.csv.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np

from common import RUNS, CsvAppender, generate_stimulus, run_and_measure

SETTINGS = {
    'default': {},
    'lum_off': {'lum_from_motion_enabled': False},
}
SPEEDS = [0, 7.5, 15, 30, 45, 60, 90, 120, 180, 240]  # deg/s
FLICKER = [0.75, 1.55]
REPEATS = [0, 1, 2]
AVG_SPAWN_RADIUS = (0.5 + 0.8) / 2 / 2  # canvas widths; mean radius of the donut
FIELDS = ['job_id', 'condition', 'rotate_speed', 'motion_speed', 'speed_deg_s', 'flicker', 'rep', 'setting',
          'power_shift', 'freq_at_peak', 'static_oot']


def jobs():
    """One job = one stimulus: (job_id, condition, rotate_speed, pingpong_speed, speed_deg_s, flicker, rep)."""
    out = []
    for f in FLICKER:
        for rep in REPEATS:
            for v in SPEEDS:
                out.append((f'b_coh_{v:g}_f{f:g}_r{rep}', 'coherent', float(v), 0.0, float(v), f, rep))
                if v > 0:
                    pp = round(float(AVG_SPAWN_RADIUS * np.deg2rad(v)), 6)
                    out.append((f'b_inc_{v:g}_f{f:g}_r{rep}', 'incoherent', 0.0, pp, float(v), f, rep))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--n-workers', type=int, default=1)
    p.add_argument('--out-csv', type=Path, default=None)
    a = p.parse_args()
    a.out_csv = a.out_csv or RUNS / f'central_ablation_w{a.worker}.csv'
    out = CsvAppender(a.out_csv, FIELDS, key=lambda r: (r['job_id'], r['setting']))
    for k, (jid, cond, rot, pp, spd, f, rep) in enumerate(jobs()):
        if k % a.n_workers != a.worker:
            continue
        todo = [s for s in SETTINGS if not out.has(dict(job_id=jid, setting=s))]
        if not todo:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            stim = Path(tmp) / 'stimulus'
            generate_stimulus('pingpong', rot, pp, f, stim)
            for s in todo:
                res = run_and_measure(stim, Path(tmp) / 'runs', s, **SETTINGS[s])
                out.add(dict(job_id=jid, condition=cond, rotate_speed=rot, motion_speed=pp,
                             speed_deg_s=round(spd, 4), flicker=f, rep=rep, setting=s, **res))
                print(f'{jid} {s}: power shift {res["power_shift"]:.3g}', flush=True)
