# Author: Aravind Battaje

from dataclasses import dataclass
from enum import Enum

@dataclass(frozen=True)
class VisuConfig:
    """Visualization configuration"""

    plot : bool = True
    """If True, the results will be plotted"""

    class PlotLevel(Enum):
        BASIC = 0
        """Basic plots"""

        MORE = 1
        """Basic plots + advanced plots"""

        EVEN_MORE = 2
        """Basic plots + advanced plots + even more advanced plots"""

        ALL = 5
        """All plots"""

    plot_level : PlotLevel = PlotLevel.BASIC
    """Level of plots to be generated"""

    @dataclass(frozen=True)
    class VisuFilesConfig:
        """Visualization files configuration"""

        img_eff_input : str = r"eff_input_*.png"
        """Glob pattern to identify effective input image files"""

        object_motion : str = r"object_motion_mean_*.png"
        """Glob pattern to identify motion mean image files"""

        object_luminance : str = r"object_luminance_mean_*.png"
        """Glob pattern to identify luminance mean image files"""

    files_config : VisuFilesConfig = VisuFilesConfig()