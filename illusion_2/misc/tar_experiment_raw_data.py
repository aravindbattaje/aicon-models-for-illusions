# Author: Aravind Battaje

from dataclasses import dataclass
import tyro

from pathlib import Path

import logging
import datetime, time

import tarfile

@dataclass(frozen=True)
class ArgsConfig:
    """Tar experiment raw data"""

    all_exp_data_dir : tyro.conf.Positional[Path]
    """Path to the directory containing all the experiment data directories"""

    delete_after_tar : bool = False
    """Delete the directory after tar"""

    def __post_init__(self):
        if not self.all_exp_data_dir.exists():
            raise FileNotFoundError(f"{self.all_exp_data_dir} not found")
        if not self.all_exp_data_dir.is_dir():
            raise ValueError(f"{self.all_exp_data_dir} is not a directory")
        
def main(config_args: ArgsConfig):
    logging.info(f"Starting at {datetime.datetime.now()}")

    if config_args.delete_after_tar:
        logging.warning("Deleting the directories after tarring. This is a dangerous operation!")
        logging.warning("Exit in the next 5 seconds if this is not intended!")
        for i in range(5, 0, -1):
            logging.warning(f"Starting in {i} seconds...")
            time.sleep(1)
    
    # Find all sub-directories that have the name
    # "multi_experiments*" in the given directory
    # and only tar (with compress) those directories with the same name

    all_exp_data_dir = config_args.all_exp_data_dir
    all_exp_data_dirs = list(all_exp_data_dir.glob('multi_experiments*'))
    all_exp_data_dirs = [x for x in all_exp_data_dirs if x.is_dir()]

    if len(all_exp_data_dirs) == 0:
        logging.error("No 'multi_experiments*' directories found in the given directory.")
        return
    logging.info(f"Found {len(all_exp_data_dirs)} 'multi_experiments*' directories.")

    for exp_data_dir in all_exp_data_dirs:
        logging.info(f"Processing {exp_data_dir}")
        tar_file = exp_data_dir.with_suffix('.tar.bz2')
        with tarfile.open(tar_file, 'w:bz2') as tar:
            tar.add(exp_data_dir, arcname=exp_data_dir.name)
        logging.info(f"Tarred to {tar_file}")

        # Delete every file and folder from the directory 
        # and the directory itself
        # SUPER DANGEROUS!!!
        if config_args.delete_after_tar:
            for file in exp_data_dir.glob('*'):
                if file.is_file():
                    file.unlink()
                else:
                    for f in file.glob('*'):
                        f.unlink()
                    file.rmdir()
            exp_data_dir.rmdir()
            logging.info(f"Deleted {exp_data_dir}")


if __name__ == '__main__':
    logging.basicConfig(
            level=logging.INFO,
            format='[%(levelname)s] %(message)s')
    
    config_args = tyro.cli(ArgsConfig)
    main(config_args)