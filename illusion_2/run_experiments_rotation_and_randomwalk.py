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
    LuminanceDonutRandomInitRotationAndRandomWalkConfig,
    LuminanceDonutRandomInitRotationAndRandomWalkSketch
)

from models import LuminanceSilencingByMotionModel

import subprocess

print("WARNING: This script is only meant for running experiments 'automatically' with different parameters."
      " Some parameters maybe set in command line, but some are simply hard-coded!")

@dataclass(frozen=True)
class MetaExperimentConfig:
    """Run multiple experiments using chosen range of parameters.
    """

    stimuli_rotation_start_stop_num: Tuple[float, float, int] = (-200, 200, 11)
    """The range of rotation speeds to run experiments with."""

    stimuli_randomwalk_start_stop_num: Tuple[float, float, int] = (0.1, 1, 11)
    """The range of random walk speeds to run experiments with."""

    stimuli_flicker_start_stop_num: Tuple[float, float, int] = (0.2, 2, 11)
    """The range of flicker frequencies to run experiments with."""

    stimuli_num_dots : int = 100
    """The number of dots in the donut."""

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
experiment_randomwalk_speeds = np.linspace(*meta_experiments_config.stimuli_randomwalk_start_stop_num)
experiment_flicker_freqs = np.linspace(*meta_experiments_config.stimuli_flicker_start_stop_num)

# Combine all combinations of parameters into one giant parameter array
experiment_sweep_params = np.stack(np.meshgrid(
    experiment_rotation_speeds,
    experiment_randomwalk_speeds,
    experiment_flicker_freqs,
    indexing='ij'), axis=-1).reshape(-1, 3)


experiment_progress_bar = tqdm(experiment_sweep_params)
for rotation_speed, randomwalk_speed, flicker_freq in experiment_progress_bar:
    experiment_progress_bar.set_postfix(
        {"rots": rotation_speed,
         "rwlk": randomwalk_speed,
         "freq": flicker_freq})

    with TemporaryDirectory() as tmpdir:
        # NOTE the right way to generate stimuli is to use the following code
        # where a sketch is created and run right here. But Py5 has some
        # weird memory issues, because of its Java backend, and ends up
        # taking up all the memory! I tried several things, like `del stimuli_sketch`,
        # but that does do the trick and tried to put it in a multiprocess, 
        # and even suspected it might be something to do with logging.
        # But in the end, I couldn't find out a better solution but use subprocess.
        # It is DIRTY, but it works!
        # # Generate stimuli; this would dump the stimuli in the temporary directory
        # stimuli_config = LuminanceDonutRandomInitRotationAndRandomWalkConfig(
        #     rotate_speed=rotation_speed,
        #     randomwalk_speed=randomwalk_speed,
        #     flicker_freq=flicker_freq,
        #     num_dots=meta_experiments_config.stimuli_num_dots,
        #     num_frames_to_record=meta_experiments_config.stimuli_num_frames,
        #     record_output_dir=Path(tmpdir),
        #     only_record=True)
        # stimuli_sketch = LuminanceDonutRandomInitRotationAndRandomWalkSketch(
        #     stimuli_config, log_silent=True)
        # stimuli_sketch.run_sketch()

        # Using subprocess to generate stimuli
        ret = subprocess.run(
            ['python', 
             'generate_stimuli/luminance/donut/random_init_placement/rotation_and_randomwalk.py',
             '--rotate_speed', str(rotation_speed),
             '--randomwalk_speed', str(randomwalk_speed),
             '--flicker_freq', str(flicker_freq),
             '--num_dots', str(meta_experiments_config.stimuli_num_dots),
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
            name=f"rotation_and_randomwalk_{rotation_speed}_{randomwalk_speed}_{flicker_freq}",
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
        





