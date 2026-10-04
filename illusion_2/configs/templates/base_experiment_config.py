# Author: Aravind Battaje

from dataclasses import dataclass
from pathlib import Path
import logging

from .base_io_config import IOConfig
from .base_logging_config import LoggingConfig
from .base_visualization_config import VisuConfig

@dataclass
class ExperimentConfig:
    """Experiment configuration"""

    name : str
    """Name of the experiment.
    This will also be the name of directory inside `output_toplevel_dir`."""

    io_config : IOConfig = IOConfig()
    """Input/Output configuration"""

    @property
    def experiment_dir(self) -> Path:
        """Directory where all experiment data will be stored."""
        return self.io_config.output_toplevel_dir / self.name
    
    logging_config : LoggingConfig = LoggingConfig()
    """Logging configuration"""

    visu_config : VisuConfig = VisuConfig()
    """Visualization configuration"""
    
    num_steps : int = -1
    """Number of steps of the experiment:
    If -1, the experiment will run until completion (roughly number of images in stimuli).
    If >0, the experiment will run for min(specified number of steps, total steps)."""

    progress_bar : bool = True
    """If True, a bar indicating the progress of the experiment will be shown."""

    use_gt_dxdt : bool = False
    """If True, ground truth dx/dt will be used in the model.
    If motion filter in the model only accumulates from the 'slow' 
    path, then without ground truth dx/dt, for faster speeds, there will be 
    significant delay in the motion estimation."""

    use_cuda : bool = False
    """If True, CUDA will be used for PyTorch, if available"""

    # Ablation switch. The default is the full model.
    lum_from_motion_enabled : bool = True
    """If False, skip ObjectLuminanceFilter.update_from_fast_path, i.e. the
    luminance-side update through the central motion-luminance
    (spatiotemporal) interconnection."""

    _cached_device = None
    @property
    def device(self):
        """Device that will be used for the experiment"""

        def _get_device():
            """Get the device that will be used for the experiment"""
            try:
                import torch
            except ImportError:
                logging.error("PyTorch not installed, cannot determine device!")
                return None
            
            if torch.cuda.is_available() and self.use_cuda:
                return torch.device("cuda")
            elif not torch.cuda.is_available() and self.use_cuda:
                logging.warning("CUDA not available, using CPU.")
                return torch.device("cpu")
            else:
                return torch.device("cpu")

        self._cached_device = self._cached_device or _get_device()
        return self._cached_device



# Simple test/example
if __name__ == '__main__':
    import tyro

    selectable_configs = {}

    selectable_configs["exp_1"] = ExperimentConfig(
        name = "exp_1",
        io_config = IOConfig(
            input_stimuli_dir = Path.cwd() / "test_input_stimuli"))
    selectable_configs["exp_2"] = ExperimentConfig(
        name = "exp_2",
        io_config = IOConfig(
            img_glob = "*.jpg", order_by_number = False),
        num_steps = 10)
    
    union_of_configs = tyro.extras.subcommand_type_from_defaults(selectable_configs)
    config_args = tyro.cli(union_of_configs)

    # Plain-print the config
    print(config_args)
