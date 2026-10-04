"""SI: Illusion 2 variation of the stimulus flicker frequency (model units; not comparable to the
frequencies of the psychophysical experiments).

Published model on the rotation + random-walk stimuli of illusion_2/run_experiments_rotation_and_randomwalk.py:
fixed rotation 0/30/60/120/240 deg/s x random walk 0-2 canvas widths/s, at flicker 0.65-1.75 Hz in
0.1 Hz steps, 3 independent stimuli (repeats) each.

    cd illusion_2 && uv run python ../supplementary/illusion_2/run_frequency.py [--worker I --n-workers N]

Appends to runs/frequency_w<worker>.csv (or --out-csv); rows already present are skipped, so an
interrupted run can be resumed. The committed data are data/frequency.csv.
"""
import argparse
import itertools
import tempfile
from pathlib import Path

from common import RUNS, CsvAppender, generate_stimulus, run_and_measure

FLICKER = [0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65, 1.75]
REPEATS = [0, 1, 2]
ROTATIONS = [0.0, 30.0, 60.0, 120.0, 240.0]           # deg/s
RANDOM_WALKS = [0.0, 0.1, 0.2, 0.4, 0.75, 1.0, 1.5, 2.0]  # canvas widths/s
FIELDS = ['flicker_freq', 'repeat', 'rotate_speed', 'randomwalk_speed', 'power_shift', 'freq_at_peak', 'static_oot']


def key(r):
    return tuple(float(r[c]) for c in FIELDS[:4])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--n-workers', type=int, default=1)
    p.add_argument('--out-csv', type=Path, default=None)
    a = p.parse_args()
    a.out_csv = a.out_csv or RUNS / f'frequency_w{a.worker}.csv'
    out = CsvAppender(a.out_csv, FIELDS, key=key)
    for k, (f, rep, rot, rw) in enumerate(itertools.product(FLICKER, REPEATS, ROTATIONS, RANDOM_WALKS)):
        if k % a.n_workers != a.worker:
            continue
        row = dict(flicker_freq=f, repeat=rep, rotate_speed=rot, randomwalk_speed=rw)
        if out.has(row):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            generate_stimulus('randomwalk', rot, rw, f, Path(tmp) / 'stimulus')
            res = run_and_measure(Path(tmp) / 'stimulus', Path(tmp) / 'runs', f'rr_{rot}_{rw}_{f}_r{rep}')
        out.add(dict(row, **res))
        print(f'f={f} rep={rep} rot={rot} rw={rw}: power shift {res["power_shift"]:.3g}', flush=True)
