# Author: Aravind Battaje

from .templates.base_experiment_config import ExperimentConfig, IOConfig
from typing import Dict
from pathlib import Path

example_configs_dict : Dict[str, ExperimentConfig] = {}

# Populate concrete instances to example_configs_dict below:

example_configs_dict["example_pure_rotation"] = ExperimentConfig(
    name="example_pure_rotation",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "input_stimuli" / "example_pure_rotation"),
        ),
)

example_configs_dict["example_pingpong"] = ExperimentConfig(
    name="example_pingpong",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "input_stimuli" / "example_pingpong"),
        ),
)

example_configs_dict["example_rotation_and_randomwalk"] = ExperimentConfig(
    name="example_rotation_and_randomwalk",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "input_stimuli" / "example_rotation_and_randomwalk"),
        ),
)
