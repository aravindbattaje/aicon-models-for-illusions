"""Shared code for the Illusion 2 SI runners: generate one stimulus, run the model on it, measure silencing.

Silencing = `power_shift_at_power_shift_peak` of illusion_2/analyze_experiment_data.py, the function
the dump_experiments_data_* scripts use. Stimuli come from the same generators and arguments as
illusion_2/run_experiments_*.py (100 dots, 600 frames at 60 Hz: 300 static, then 300 moving). They
are not seeded, so a re-run reproduces the committed data statistically, not bit-for-bit.
"""
import csv
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
I2 = HERE.parents[1] / 'illusion_2'
DATA = HERE / 'data'
RUNS = HERE / 'runs'  # output of fresh runs (gitignored)
sys.path.insert(0, str(I2))
os.chdir(I2)  # the generator scripts and IOConfig defaults are cwd-relative

from configs import ExperimentConfig, IOConfig, LoggingConfig, VisuConfig  # noqa: E402
from models import LuminanceSilencingByMotionModel  # noqa: E402
from analyze_experiment_data import AnalyzeExperimentData, AnalyzeExperimentDataConfig  # noqa: E402

GENERATORS = {
    'pingpong': 'generate_stimuli/luminance/donut/random_init_placement/rotation_and_1dpingpong.py',
    'randomwalk': 'generate_stimuli/luminance/donut/random_init_placement/rotation_and_randomwalk.py',
}
NUM_DOTS, NUM_FRAMES = 100, 600


def generate_stimulus(gen, rotate, motion, flicker, out_dir):
    """gen: 'pingpong' (motion = 1D ping-pong speed) or 'randomwalk' (motion = random-walk speed)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    motion_flag = '--pingpong_speed' if gen == 'pingpong' else '--randomwalk_speed'
    subprocess.run([sys.executable, GENERATORS[gen], '--rotate_speed', str(rotate), motion_flag, str(motion),
                    '--flicker_freq', str(flicker), '--num_dots', str(NUM_DOTS),
                    '--num_frames_to_record', str(NUM_FRAMES), '--record_output_dir', str(out_dir),
                    '--only_record'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    n_json = len(list(Path(out_dir).glob('img*.json')))
    assert n_json == NUM_FRAMES, f'stimulus generation failed ({n_json} frames) for {gen} {rotate} {motion} {flicker}'


def run_and_measure(stim_dir, out_parent, name, **switches):
    """Run the model on stim_dir with ExperimentConfig switches; return the silencing measures.

    The raw per-step output is deleted afterwards.
    """
    cfg = ExperimentConfig(name=name, io_config=IOConfig(input_stimuli_dir=Path(stim_dir), output_toplevel_dir=Path(out_parent)),
                           visu_config=VisuConfig(plot=False), logging_config=LoggingConfig(log_to_file=True),
                           progress_bar=False, **switches)
    model = LuminanceSilencingByMotionModel(cfg)
    for step_ix in range(model.input_data_length):
        model.step(step_ix)
    while logging.root.handlers:
        logging.root.removeHandler(logging.root.handlers[-1])
    logging.disable(logging.WARNING)
    res = AnalyzeExperimentData(AnalyzeExperimentDataConfig(cfg.experiment_dir)).run()
    logging.disable(logging.NOTSET)
    shutil.rmtree(cfg.experiment_dir)
    return dict(power_shift=float(res['power_shift_at_power_shift_peak']),
                freq_at_peak=float(res['frequency_at_power_shift_peak']),
                static_oot=bool(res['static_power_shift_out_of_tolerance']))


class CsvAppender:
    """Append rows to a CSV and skip keys it already has, so an interrupted run can be resumed."""

    def __init__(self, path, fields, key):
        self.path, self.key = Path(path), key
        self.done = set()
        if self.path.exists():
            with open(self.path) as f:
                self.done = {key(r) for r in csv.DictReader(f)}
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, 'a', newline='')
        self.w = csv.DictWriter(self.fh, fieldnames=fields)
        if new:
            self.w.writeheader()

    def has(self, row):
        return self.key({k: str(v) for k, v in row.items()}) in self.done

    def add(self, row):
        self.w.writerow(row)
        self.fh.flush()
