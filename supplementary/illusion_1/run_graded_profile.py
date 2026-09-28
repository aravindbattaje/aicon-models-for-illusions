"""SI: Illusion 1 graded profile. Color covariance vs outline rotation (the 8 Exp. 1A rotation
levels) as the color process-noise gain g_c goes from 1 (default) to 0.03 (its Fig. 3b row 3
value), at the default shape process noise r_s = 2.5.

    cd illusion_1 && uv run python ../supplementary/illusion_1/run_graded_profile.py

Writes data/graded_profile.csv: one row per g_c x rotation.
"""
from common import ROTATIONS, RUNS, classify, run_model, write_csv

COLOR_PROCESS_NOISE_GAIN = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1, 0.03]

if __name__ == '__main__':
    rows = []
    for g in COLOR_PROCESS_NOISE_GAIN:
        for rot in ROTATIONS:
            c = classify(run_model(RUNS / 'graded_profile' / f'g{g:g}_rot{rot:g}', rot, 1.0,
                                   {'shape_process_noise': 2.5, 'color_process_noise_gain': g}))
            rows.append(dict(shape_process_noise=2.5, color_process_noise_gain=g, rotation=rot, **c))
    write_csv('graded_profile.csv', rows)
