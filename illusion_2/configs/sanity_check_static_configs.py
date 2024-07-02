# Author: Aravind Battaje

from .templates.base_experiment_config import ExperimentConfig, IOConfig
from typing import Dict
from pathlib import Path

sanity_check_configs_dict : Dict[str, ExperimentConfig] = {}

# Populate concrete instances to sanity_check_configs_dict below:

sanity_check_configs_dict["sanity_check_2dots_move"] = ExperimentConfig(
    name="sanity_check_2dots_move",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "input_stimuli" / "sanity_check_2dots_move"),
        ),
)

sanity_check_configs_dict["sanity_check_2dots_static"] = ExperimentConfig(
    name="sanity_check_2dots_static",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "input_stimuli" / "sanity_check_2dots_static"),
        ),
)

sanity_check_configs_dict["sanity_check_14dots_move"] = ExperimentConfig(
    name="sanity_check_14dots_move",
    io_config=IOConfig(
        input_stimuli_dir = (
            Path.cwd() / "input_stimuli" / "sanity_check_14dots_move"),
        ),
)