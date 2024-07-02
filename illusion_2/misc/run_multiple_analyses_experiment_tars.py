# This script runs the analysis on the experiment data stored in tar files.
# This is like a meta-script that runs the script dump_experiment_tars_data_rotation_and_randomwalk.py
# by going through a list of folder provided by the user, and then running the script on each folder.
# Use subprocess to call the script dump_experiment_tars_data_rotation_and_randomwalk.py
# Additionally run plot scripts on the output of the dump_experiment_tars_data_rotation_and_randomwalk.py

from dataclasses import dataclass
import tyro
from typing import Tuple
from pathlib import Path

import logging
import subprocess

@dataclass(frozen=True)
class ArgsConfig:
    """Meta script to run dump_experiment_tars_data_rotation_and_randomwalk.py"""

    dirs: Tuple[Path, ...]
    """Paths to multiple directories containing multi-experiment tars."""

# NOTE this script does not have a whole lot of error handling. It is assumed that the user
# will provide correct inputs with the right structure.

if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(message)s')

    config_args = tyro.cli(ArgsConfig)

    path_to_dump_experiment_tars_data_rotation_and_randomwalk = Path(
        "../dump_experiment_tars_data_rotation_and_randomwalk.py")
    if not path_to_dump_experiment_tars_data_rotation_and_randomwalk.exists():
        logging.error(f"A script to run in this meta-script not found!")
        logging.error(f"Make sure following script is in the right path: {path_to_dump_experiment_tars_data_rotation_and_randomwalk}")
        exit()

    path_to_plot_experiments_rotation_and_randomwalk = Path(
        "../plot_experiments_rotation_and_randomwalk.py")
    if not path_to_plot_experiments_rotation_and_randomwalk.exists():
        logging.error(f"A script to run in this meta-script not found!")
        logging.error(f"Make sure following script is in the right path: {path_to_plot_experiments_rotation_and_randomwalk}")
        exit()

    for dir_with_multi_experiment_tars in config_args.dirs:
        if not dir_with_multi_experiment_tars.is_dir():
            logging.error(f"Path not a directory: {dir_with_multi_experiment_tars}")
            continue
        dir_with_multi_experiment_tars = dir_with_multi_experiment_tars.resolve()

        # First run the script to dump the data
        logging.info(f"Running dump script on directory: {dir_with_multi_experiment_tars}")
        cmd = [
            "python",
            str(path_to_dump_experiment_tars_data_rotation_and_randomwalk),
            str(dir_with_multi_experiment_tars)
        ]
        subprocess.run(cmd)

        # Get the NEW pkl file that was created
        # Find the pkl file with the latest modified time
        pkl_files = list(dir_with_multi_experiment_tars.glob("*.pkl"))
        pkl_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        if not pkl_files:
            logging.error(f"No pkl file found in directory: {dir_with_multi_experiment_tars}")
            logging.error("Did the dump script run successfully?! Check the logs.")
            continue
        pkl_file = pkl_files[0]

        # Then run the script to plot the data
        logging.info(f"Running plot script on experiment summary data: {pkl_file}")
        cmd = [
            "python",
            str(path_to_plot_experiments_rotation_and_randomwalk),
            "--only-positive-rotations",
            str(pkl_file)
        ]
        subprocess.run(cmd)