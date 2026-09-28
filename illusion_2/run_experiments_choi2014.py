# Author: Aravind Battaje

from dataclasses import dataclass
import tyro
from typing import Tuple

import numpy as np

from tqdm import tqdm

from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path
import logging
import shutil

from configs import (
    ExperimentConfig, 
    IOConfig, 
    VisuConfig,
    LoggingConfig )

from generate_stimuli import (
    LuminanceDonutRegularInitPureRotationSketch,
    LuminanceDonutRegularInitPureRotationConfig
)

from models import LuminanceSilencingByMotionModel

import subprocess

print("WARNING: This script is only meant for running experiments 'automatically' with different parameters."
      " Some parameters maybe set in command line, but some are simply hard-coded!")

@dataclass(frozen=True)
class MetaExperimentConfig:
    """Run multiple experiments using chosen range of parameters, targeting predictions
    for Choi, Bovik, and Cormack, 2014, “Spatiotemporal Flicker Detector Model of Motion Silencing.”.
    """

    stimuli_rotation_start_stop_num: Tuple[float, float, int] = (-200, 200, 11)
    """The range of rotation speeds to run experiments with. NOTE: the rotation speed will be rounded to the nearest integer."""

    stimuli_flicker_start_stop_num: Tuple[float, float, int] = (0.2, 2, 11)
    """The range of flicker frequencies to run experiments with."""

    stimuli_num_rings : int = 1
    """The number of rings in the donut. The authors only use one ring
    for their experiments and amenability to their model."""

    stimuli_num_dots_per_ring : Tuple[int, int, int] = (3, 24, 3)
    """The number of dots in a ring. NOTE: be careful with specifying the stride for this parameter (int!).
    The authors use 6, 12, 18, 24 dots in their experiments."""

    stimuli_num_frames : int = 600
    """The number of frames of stimuli (half length static, half length moving)."""

    use_cuda : bool = False
    """If True, use CUDA for running the model.
    Takes a LOT of extra memory, but better for multiple jobs."""

    # Does not work with Python 3.8! It is only available 3.12 onwards!
    # retain_stimuli_in_tmpdir : bool = False
    # """If True, the stimuli will be retained in the temporary directory.
    # ONLY FOR DEBUGGING PURPOSES!"""

    generate_experiment_visus : bool = False
    """If True, generate visualizations for the experiments."""

    experiments_parent_dir : Path = (
        Path.cwd() / "output" / 
        f"multi_experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    """The directory where all the experiment outputs will be saved."""


meta_experiments_config = tyro.cli(MetaExperimentConfig) 

experiment_rotation_speeds = np.linspace(*meta_experiments_config.stimuli_rotation_start_stop_num)
experiment_flicker_freqs = np.linspace(*meta_experiments_config.stimuli_flicker_start_stop_num)
experiment_num_dots_per_ring = np.arange(*meta_experiments_config.stimuli_num_dots_per_ring)

# Combine all combinations of parameters into one giant parameter array
experiment_sweep_params = np.stack(np.meshgrid(
    experiment_rotation_speeds,
    experiment_flicker_freqs,
    experiment_num_dots_per_ring,
    indexing='ij'), axis=-1).reshape(-1, 3)


experiment_progress_bar = tqdm(experiment_sweep_params)
for rotation_speed, flicker_freq, num_dots_per_ring in experiment_progress_bar:
    experiment_progress_bar.set_postfix(
        {"rots": rotation_speed,
         "freq": flicker_freq,
         "dots": int(num_dots_per_ring)})

    with TemporaryDirectory() as tmpdir:
        # NOTE: Need to use subprocess to generate stimuli, instead of directly using the module!
        ret = subprocess.run(
            ['python', 
             'generate_stimuli/luminance/donut/regular_init_placement/pure_rotation.py',
             '--rotate_speed', str(int(rotation_speed)),
             '--flicker_freq', str(flicker_freq),
             '--num_dots_per_ring', str(int(num_dots_per_ring)),
             '--num_rings', str(meta_experiments_config.stimuli_num_rings),
             '--num_frames_to_record', str(meta_experiments_config.stimuli_num_frames),
             '--record_output_dir', str(tmpdir),
             '--only_record'],
             stderr=subprocess.DEVNULL,
             stdout=subprocess.DEVNULL) # suppress its logging output

        # Create experiment instance
        this_experiment_io_config = IOConfig(
            input_stimuli_dir = Path(tmpdir),
            output_toplevel_dir=meta_experiments_config.experiments_parent_dir,
        )
        this_experiment_visu_config = VisuConfig(
            plot=meta_experiments_config.generate_experiment_visus)
        this_experiment_logging_config = LoggingConfig(
            log_to_file=True) 
        this_experiment_config = ExperimentConfig(
            name=f"choi2014_{rotation_speed}_{flicker_freq}_{num_dots_per_ring}",
            io_config=this_experiment_io_config,
            visu_config=this_experiment_visu_config,
            logging_config=this_experiment_logging_config,
            progress_bar=False,
            use_cuda=meta_experiments_config.use_cuda,)
        this_experiment_model = LuminanceSilencingByMotionModel(this_experiment_config)
        
        # Copy stimuli generation parameters to experiment directory
        # copy config_args.pkl file from temporary directory to the experiment directory
        # This is for future reference, and to keep track of the parameters used
        # for generating the stimuli
        shutil.copy(Path(tmpdir) / "config_args.pkl", 
                    this_experiment_config.experiment_dir / "stimuli_generation_args.pkl")
        shutil.copy(Path(tmpdir) / "config_args.txt", 
                    this_experiment_config.experiment_dir / "stimuli_generation_args.txt")

        # Run the experiment on the model using stimuli in temporary directory
        for step_ix in range(this_experiment_model.input_data_length):
            this_experiment_model.step(step_ix)

        # Without resetting the logging file using the following HACK...
        while logging.root.handlers:
            logging.root.removeHandler(logging.root.handlers[-1])
        # ...before/after each experiment, logging would keep writing
        # to the log file opened in the first experiment. 
        





