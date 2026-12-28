# Supplementary analyses

This folder contains the ablations and parameter variations shown in the Supplementary Information (SI).
Each item below has a runner, its data and its figure.

They use three model parameters, whose defaults give the model of the main text:

| Illusion | Parameter | Where | Default |
|---|---|---|---|
| 1 | `shape_process_noise` (r_s) | `[ModelParameters]` of the run config | 2.5 |
| 1 | `color_process_noise_gain` (g_c) | `[ModelParameters]` of the run config | 1 |
| 2 | `lum_from_motion_enabled` | `ExperimentConfig` (`--no-lum-from-motion-enabled`) | True |

## SI items

Run every command from the illusion's own folder, with the `uv` environment described in
`illusion_1/README.md` or `illusion_2/README.md`. The Illusion 1 figure script needs pandas, which is
not in that lockfile, so it runs with `uv run --with pandas`.

| # | SI item | Runner | Data | Figure |
|---|---|---|---|---|
| 1 | Illusion 1, Fig. 3b rows 3 and 4 (main text): row 3 = r_s 0.5 and g_c 0.03, row 4 = r_s 0.5; all else default | `illusion_1/run_fig3b_rows.py` runs `illusion_1/run_configs/fig3b_row{3,4}_default.ini` | (checks SHA-256) | - |
| 2 | Illusion 1 ablation: interconnection on (`strategy: default`) vs removed (`strategy: nointeraction`) at the 16 Exp. 1A outline levels | `illusion_1/run_ablation.py` | `illusion_1/data/ablation.csv` | `illusion_1/figures/SI_I1_ablation_onoff` |
| 3 | Illusion 1 percept type over r_s x g_c at the unmodified outline, with F4 / S8 / M8 examples (default, row 4, row 3) | `illusion_1/run_percept_map.py` | `illusion_1/data/percept_map.csv` | `illusion_1/figures/SI_I1_percept_map` |
| 4 | Illusion 1 graded profile: color covariance vs outline rotation along g_c (1 -> 0.03) at r_s = 2.5 | `illusion_1/run_graded_profile.py` | `illusion_1/data/graded_profile.csv` | `illusion_1/figures/SI_I1_graded_profile` |
| 5 | Illusion 2 ablation of the central motion-luminance interconnection. Rows 0.75 / 1.55 Hz; columns: with and without the interconnection | `illusion_2/run_central_ablation.py` | `illusion_2/data/central_ablation.csv` | `illusion_2/figures/SI_I2_central_ablation` |
| 6 | Illusion 2 variation of flicker frequency: examples at 0.75 / 1.15 / 1.35 / 1.55 Hz and the random-walk trend over 0.65-1.75 Hz, n = 3 stimuli per frequency | `illusion_2/run_frequency.py` | `illusion_2/data/frequency.csv` | `illusion_2/figures/SI_I2_frequency` (values in `SI_I2_frequency_slope.csv`) |

Figures are written as `.png` and `.pdf`. To re-render all of them from the committed data:

```bash
cd illusion_1 && uv run --with pandas python ../supplementary/illusion_1/make_figures.py
cd illusion_2 && uv run python ../supplementary/illusion_2/make_figures.py
```

`illusion_1/make_figures.py` re-runs the three example percepts (a few seconds each) and checks their
category and covariance against `percept_map.csv`. `illusion_2/make_figures.py` checks that every plotted
frequency has n = 3 stimuli and passes the analyzer's static-phase check.

### Re-running the models

**Illusion 1** is deterministic, and each run takes a few seconds. A runner overwrites its file in
`illusion_1/data/`, and a re-run reproduces the committed file exactly.

```bash
cd illusion_1
uv run python ../supplementary/illusion_1/run_fig3b_rows.py      # item 1
uv run python ../supplementary/illusion_1/run_ablation.py        # item 2, 32 runs
uv run python ../supplementary/illusion_1/run_percept_map.py     # item 3, 88 runs
uv run python ../supplementary/illusion_1/run_graded_profile.py  # item 4, 72 runs
```

Each run is the same as `python main.py -c <config> -n -x` on a config with the outlines of one Exp. 1A
level (see `illusion_1/common.py`). The runners only run it in-process, which saves the JAX start-up
for every run.

**Illusion 2** stimuli are generated fresh for every run and are not seeded, so a re-run reproduces
the committed data statistically, not bit-for-bit. The runners append to
`illusion_2/runs/<item>_w<worker>.csv` (gitignored) and skip rows that are already there, so a run can
be split over workers and resumed:

```bash
cd illusion_2
for w in 0 1 2 3 4 5 6; do
  uv run python ../supplementary/illusion_2/run_central_ablation.py --worker $w --n-workers 7 &
done; wait                        # item 5: 114 stimuli x 2 settings, ~5 s per model run
for w in 0 1 2 3 4 5 6; do
  uv run python ../supplementary/illusion_2/run_frequency.py --worker $w --n-workers 7 &
done; wait                        # item 6: 1440 stimuli, ~30 s per model run
```

To plot fresh results, concatenate the worker files into `illusion_2/data/<item>.csv` (one header).

In item 5, both settings run on the same stimulus, so differences between them are paired.

**Frequencies are model units.** The Illusion 2 frequencies are values of the model's input stimulus
and are not comparable to the frequencies used in the psychophysical experiments.

## SI parameter symbols -> code

### Illusion 1 (Tables S1-S2)

Line numbers refer to `illusion_1/main.py` and `illusion_1/shape_filter.py`.

| SI symbol | Value | Code |
|---|---|---|
| r_s | 2.5 | `shape_process_noise` in `[ModelParameters]`: process noise of each shape estimator |
| r_c | 5.0 | `main.py:98`, the color process noise when there is no shape feedback: the first frame in `default`, every frame in `nointeraction` and `color_to_shape_interaction`. It also sets the initial color covariance (r_c * g_c * I) |
| g_c | 1 | `color_process_noise_gain` in `[ModelParameters]`: multiplies all color process noise, i.e. r_c (and so the initial color covariance) and C after clipping (`main.py:174-175`) |
| S | 50 / 5 | `shape_filter.py:95` / `:133`: divisors on r_s when the shape is also found in the color estimates (update step / predict-only step) |
| C | clip(2 \|\|Sigma_shape\|\|, 0.1, 3) | `main.py:160-173`. With shape feedback, the color process noise **is** this value inside a tracked shape, and clip(3 * 2, 0.1, 3) = 3 outside |
| shape removal threshold | 3 | `main.py:137`; also the upper clip of C |
| theta_s | 0.75 | `main.py:163` |
| c_fill | 20 | `main.py:211` |
| color measurement-noise scale | 0.33 | `main.py:97` |
| c_AE | 7750 | `main.py:241` |

`color_process_noise_gain` scales both the default color noise r_c and the shape-derived noise C.
Scaling r_c alone (5.0 -> 0.15) does not give row 3. It gives a single-colored percept with a covariance
of about 10^3. Other `[ModelParameters]` keys are rejected.

**Ablation.** `strategy` in `[ExecParameters]`: `default` (both directions of the
interconnection), `nointeraction` (the SI ablation), and one direction each with
`shape_to_color_interaction` / `color_to_shape_interaction`.

### Illusion 2 (Tables S3-S4)

The ablation switch is a field of `ExperimentConfig` (`illusion_2/configs/templates/base_experiment_config.py`).
It also works as a flag of `run_once_on_stimuli_files.py`, for example
`uv run python run_once_on_stimuli_files.py example_pure_rotation --no-lum-from-motion-enabled`.
Every other value is fixed in the code:

| SI symbol | Value | Code |
|---|---|---|
| R^(motion) | diag(1e-3, 1e-3, 1e-1, 1e-1) | `object_motion_filter.py:42` |
| R^(lum) | diag(1e-2, 1e-1) | `object_luminance_filter.py:43` |
| q_pos | 1e-4 | `object_motion_filter.py:258` |
| q_slow | 1e-2 + 1e3 * \|\|v_hat\|\| | `object_luminance_filter.py:239-246` |
| q_fast | 1e-3 (luminance side) / 1 (motion side) | `object_luminance_filter.py:305` / `object_motion_filter.py:353` |
| Q_M, scale on Sigma^(lum) | 1e8 | `object_motion_filter.py:352` |
| outlier gate of the spatiotemporal interconnection | 1 (motion side; no outlier rejection on the luminance side) | `object_motion_filter.py:99` (default threshold) / `object_luminance_filter.py:123` |
| k | 2 | `object_motion_filter.py:25` |
| d_max | 0.15 | `object_motion_filter.py:26` |
| gamma_grp | 1e-3 | `object_motion_filter.py:137` |
| Delta t | 1/60 s | `models.py:254` (stimulus frame rate) |
| f | stimulus flicker frequency (model units) | `--flicker_freq` of the stimulus generators |

**Ablation.** `lum_from_motion_enabled = False` skips the luminance-side update through the motion-luminance
interconnection (`models.py`, `update_from_fast_path`).
