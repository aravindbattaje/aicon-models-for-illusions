# Author: Aravind Battaje

from .templates.base_experiment_config import ExperimentConfig
from .templates.base_io_config import IOConfig
from .templates.base_logging_config import LoggingConfig
from .templates.base_visualization_config import VisuConfig

from typing import Dict

###############################################################################
# Static configurations
# These refer to configuration
# files whose inputs are "static" and not generated
# at run-time. Those static configurations are defined
# in separate files and imported here.

static_configs_dict : Dict[str, ExperimentConfig] = {}

# Populate aggregated config instances to static_configs_dict below:

from .sanity_check_static_configs import sanity_check_configs_dict
static_configs_dict.update(sanity_check_configs_dict)

from .generated_direct_static_configs import generated_direct_configs_dict
static_configs_dict.update(generated_direct_configs_dict)

from .example_static_configs import example_configs_dict
static_configs_dict.update(example_configs_dict)

###############################################################################
