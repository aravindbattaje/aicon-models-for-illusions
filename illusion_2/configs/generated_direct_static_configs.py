# Author: Aravind Battaje

from .templates.base_experiment_config import ExperimentConfig, IOConfig
from typing import Dict
from pathlib import Path

generated_direct_configs_dict : Dict[str, ExperimentConfig] = {}

# Populate concrete instances to sanity_check_configs_dict below:

generated_direct_configs_dict["direct_random_pure_rotation"] = ExperimentConfig(
    name="direct_random_pure_rotation",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "generate_stimuli" / "output" / "luminance_donut_random_init_placement_pure_rotation"),
        ),
)

generated_direct_configs_dict["direct_regular_pure_rotation"] = ExperimentConfig(
    name="direct_regular_pure_rotation",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "generate_stimuli" / "output" / "luminance_donut_regular_init_placement_pure_rotation"),
        ),
)

generated_direct_configs_dict["direct_random_rotation_and_1dpingpong"] = ExperimentConfig(
    name="direct_random_rotation_and_1dpingpong",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "generate_stimuli" / "output" / "luminance_donut_random_init_placement_rotation_and_1dpingpong"),
        ),
)

generated_direct_configs_dict["direct_random_rotation_and_randomwalk"] = ExperimentConfig(
    name="direct_random_rotation_and_randomwalk",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "generate_stimuli" / "output" / "luminance_donut_random_init_placement_rotation_and_randomwalk"),
        ),
)

generated_direct_configs_dict["direct_square_rotation_and_walk"] = ExperimentConfig(
    name="direct_square_rotation_and_walk",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "generate_stimuli" / "output" / "luminance_square_rotation_and_walk"),
        ),
)

generated_direct_configs_dict["direct_random_rotation_different_speeds"] = ExperimentConfig(
    name="direct_random_rotation_different_speeds",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "generate_stimuli" / "output" / "luminance_donut_random_init_placement_rotation_different_speeds"),
        ),
)
