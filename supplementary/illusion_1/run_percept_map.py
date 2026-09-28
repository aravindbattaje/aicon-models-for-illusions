"""SI: Illusion 1 percept type over shape process noise r_s x color process-noise gain g_c,
at the unmodified test outline (rotation 0, size 1). Defaults: r_s = 2.5, g_c = 1.

    cd illusion_1 && uv run python ../supplementary/illusion_1/run_percept_map.py

Writes data/percept_map.csv: one row per (r_s, g_c) with the percept category of the final frame
(see common.classify) and the values it is based on.
"""
from common import RUNS, classify, run_model, write_csv

SHAPE_PROCESS_NOISE = [0.25, 0.35, 0.5, 0.6, 0.7, 0.85, 1.0, 1.5, 2.5, 5.0, 10.0]
COLOR_PROCESS_NOISE_GAIN = [0.01, 0.03, 0.06, 0.1, 0.2, 0.4, 1.0, 3.0]


def run(s, g):
    return run_model(RUNS / 'percept_map' / f's{s:g}_g{g:g}', 0, 1.0,
                     {'shape_process_noise': s, 'color_process_noise_gain': g})


if __name__ == '__main__':
    rows = [dict(shape_process_noise=s, color_process_noise_gain=g, **classify(run(s, g)))
            for s in SHAPE_PROCESS_NOISE for g in COLOR_PROCESS_NOISE_GAIN]
    write_csv('percept_map.csv', rows)
