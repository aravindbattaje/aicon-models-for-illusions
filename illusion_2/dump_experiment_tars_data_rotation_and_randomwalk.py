# Author: Aravind Battaje

from dataclasses import dataclass
import tyro
from typing import Optional
from pathlib import Path

import logging
import datetime

from tqdm import tqdm
import pandas as pd

from analyze_experiment_data import (
    AnalyzeExperimentDataConfig, AnalyzeExperimentData)

import pickle
from generate_stimuli import (
    LuminanceDonutRandomInitRotationAndRandomWalkConfig)
from generate_stimuli import (
    LuminanceDonutRandomInitRotationAndRandomWalkConfig as StimulusConfig)
# NOTE currently only supporting one stimuli generation method
# importing LuminanceDonutRandomInitRotationAndRandomWalkConfig twice
# with two different names are done because the run_experiments script
# now uses the subprocess and there is no control over the class name used by sketch

from tempfile import TemporaryDirectory
import tarfile
from multiprocessing import Pool

@dataclass(frozen=True)
class DumpExperimentTarsAnalysesConfig:
    """Calculate and save summary statistics for multiple experiments."""

    dir_with_multi_experiment_tars: tyro.conf.Positional[Path]
    """Parent directory containing 1 or more multi-experiment tars (tars of multi-experiment directories).
    
    A multi-experiment directory within the tar should be:
        - a parent directory containing multiple experiment directories,
        - each of which must be an experiment directory that contains an experiment_config_args.pkl file.
        Any other directory structure (within the tar) will be ignored!!
    """

    dump_dir: Optional[Path] = None
    """Directory to save the summary statistics.
    When not provided, all summary statistics will be 'dumped'
    in the same directory as `dir_with_multi_experiment_tars`."""

    def __post_init__(self):
        if not self.dir_with_multi_experiment_tars.exists():
            raise FileNotFoundError(
                f"Path not found: {self.dir_with_multi_experiment_tars}")


def analyze_single_experiment_dir(experiment_dir: Path):
    logging.info(f"Analyzing experiment data in directory: {experiment_dir}")
    analyze_experiment_data_config = AnalyzeExperimentDataConfig(experiment_dir)
    analyze_experiment_data = AnalyzeExperimentData(analyze_experiment_data_config)
    experiment_analysis_summary = analyze_experiment_data.run()

    # (Try to) get the stimuli generation parameters
    stimuli_generation_params_file = experiment_dir / 'stimuli_generation_args.pkl'
    if stimuli_generation_params_file.exists():
        with open(stimuli_generation_params_file, 'rb') as f:
            stimuli_generation_params = pickle.load(f)
            assert isinstance(stimuli_generation_params, 
                              LuminanceDonutRandomInitRotationAndRandomWalkConfig)
            
            rotate_speed = stimuli_generation_params.rotate_speed
            randomwalk_speed = stimuli_generation_params.randomwalk_speed
            flicker_freq = stimuli_generation_params.flicker_freq
    else:
        rotate_speed = float('nan')
        randomwalk_speed = float('nan')
        flicker_freq = float('nan')
        print(f"WARNING: Stimuli generation parameters not found in {experiment_dir}.")

    # Populate a row of pandas dataframe with the summary statistics matched with stimuli generation parameters
    experiment_analysis_summary['rotate_speed'] = rotate_speed
    experiment_analysis_summary['randomwalk_speed'] = randomwalk_speed
    experiment_analysis_summary['flicker_freq'] = flicker_freq

    experiment_analysis_summary_pd = pd.Series(experiment_analysis_summary)

    return experiment_analysis_summary_pd

def analyze_one_multi_experiment_tar(multi_experiment_tar: Path, dump_dir: Path):
    logging.info(f"Analyzing tar: {multi_experiment_tar}")

    # Extract the tar to a temporary directory
    with TemporaryDirectory() as tmpdir:
        with tarfile.open(multi_experiment_tar, 'r') as tar:
            print(f"Extracting {multi_experiment_tar} to {tmpdir}.")
            tar.extractall(tmpdir)

        # The contents of the directory should not be more than folder
        # i.e., the multi-experiment directory
        assert len(list(Path(tmpdir).iterdir())) == 1
        multi_experiment_dir = list(Path(tmpdir).iterdir())[0]
        
        # Go through each experiment directory and analyze
        print(f"Analyzing experiments in {multi_experiment_dir}.")
        list_of_experiment_analysis_summaries = []
        for experiment_dir in multi_experiment_dir.iterdir():
            if experiment_dir.is_dir() and (
                experiment_dir / 'experiment_config_args.pkl').exists():
                list_of_experiment_analysis_summaries.append(
                    analyze_single_experiment_dir(experiment_dir))
        
        # Create a pandas dataframe from the list of pandas series
        experiment_analysis_summaries_pd = pd.concat(
            list_of_experiment_analysis_summaries, axis=1).T
        
        return experiment_analysis_summaries_pd

def main():
    print("WARNING: This script currently only works for experiments that used the stimuli "
          "with rotation and random walk generation method.")
    
    # This is to mainly suppress lowerlevel logging messages
    # So in this script, only use prints!!! This is okay because
    # this script is never meant to be imported and will be used
    # in a bespoke manner.
    logging.basicConfig(level=logging.CRITICAL)

    config_args = tyro.cli(DumpExperimentTarsAnalysesConfig)

    tar_bzs_in_dir = config_args.dir_with_multi_experiment_tars.glob('*.tar.bz2')

    if config_args.dump_dir is None:
        dump_dir = config_args.dir_with_multi_experiment_tars
    else:
        dump_dir = config_args.dump_dir
        dump_dir.mkdir(parents=True, exist_ok=True)

    # Analyze each tar in parallel
    with Pool() as pool:
        list_of_dfs = pool.starmap(
            analyze_one_multi_experiment_tar,
            [(multi_experiment_tar, dump_dir) for multi_experiment_tar in tar_bzs_in_dir])
        
    # Put all the dataframes together
    experiment_analysis_summaries_pd = pd.concat(list_of_dfs).reset_index(drop=True)
    
    # And dump it
    time_now_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Flat file
    experiment_analysis_summaries_pd.to_csv(
        dump_dir / f'from_tars_experiment_summaries_{time_now_str}.csv')

    # Excel
    experiment_analysis_summaries_pd.to_excel(
        dump_dir / f'from_tars_experiment_summaries_{time_now_str}.xlsx')

    # And a pickle
    experiment_analysis_summaries_pd.to_pickle(
        dump_dir / f'from_tars_experiment_summaries_{time_now_str}.pkl')

    print(f"Analyzed all tars and saved summaries in {dump_dir}"
          f" with timestamp: {time_now_str}.")

if __name__ == "__main__":
    main()