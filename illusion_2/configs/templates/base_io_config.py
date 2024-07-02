# Author: Aravind Battaje

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class IOConfig:
    """Input/Output configuration"""

    input_stimuli_dir : Path = Path.cwd() / "input_stimuli"
    """Directory containing input stimuli (both images and other data)."""

    input_img_glob : str = "img*.png"
    """Glob pattern to match input image files."""

    resize_input_imgs : bool = True
    """If True, resize input images to `resize_input_img_size`."""

    resize_input_img_size : Tuple[int, int] = (200, 200)
    """Size (width, height) to which input images will be resized."""

    input_objdata_glob : str = "img*.json"
    """Glob pattern to match object information metadata files."""

    order_input_by_number : bool = True
    """If True, sort files in the glob by the trailing number in the filename."""

    output_toplevel_dir : Path = Path.cwd() / "output"
    """Top-level directory where all output data will be stored."""


