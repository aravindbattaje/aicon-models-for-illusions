# Author: Aravind Battaje

from dataclasses import dataclass
import tyro
from typing import Tuple
from pathlib import Path

import logging
import datetime

from tqdm import tqdm
import numpy as np
import pandas as pd

from analyze_experiment_data import (
    AnalyzeExperimentDataConfig, AnalyzeExperimentData)

import pickle
from generate_stimuli import (
    LuminanceDonutRandomInitRotationAnd1DPingPongConfig)
from generate_stimuli import (
    LuminanceDonutRandomInitRotationAnd1DPingPongConfig as StimulusConfig)
# NOTE currently only supporting one stimuli generation method
# importing LuminanceDonutRandomInitRotationAnd1DPingPongConfig twice
# with two different names are done because the run_experiments script
# now uses the subprocess and there is no control over the class name used by sketch

@dataclass(frozen=True)
class DumpMultiExperimentAnalysesConfig:
    """Calculate and save summary statistics for multiple experiments."""

    experiment_dirs: Tuple[Path, ...]
    """Paths to multiple (multi-)experiment directories.
    
    Each directory can either be:
        1) an experiment directory that contains an experiment_config_args.pkl file, or
        2) a parent directory containing multiple experiment directories of above kind.
        Any other directory structure will be ignored!!
    """

    dump_dir: Path = Path('output')

    def __post_init__(self):
        if len(self.experiment_dirs) == 0:
            # raise ValueError("At least one experiment directory must be provided.")
            raise tyro.UnsupportedTypeAnnotationError(
                "At least one experiment directory must be provided.")
        
        for experiment_dir in self.experiment_dirs:
            if not experiment_dir.exists():
                raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")


def analyze_single_experiment(experiment_dir: Path):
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
                              LuminanceDonutRandomInitRotationAnd1DPingPongConfig)
            
            rotate_speed = stimuli_generation_params.rotate_speed
            pingpong_speed = stimuli_generation_params.pingpong_speed
            flicker_freq = stimuli_generation_params.flicker_freq

            # Calculate equivalent rotate_speed in pingpong units
            # Assumption: The average of spawn diameter for dots on the donut
            # is considered as the point to measure linear speed
            avg_spawn_radius = (
                stimuli_generation_params.donut_inner_dia + 
                stimuli_generation_params.donut_outer_dia) / 2 / 2
            rotate_speed_in_pingpong_units = avg_spawn_radius * np.deg2rad(
                rotate_speed).astype(float)
            
            # And backwards too 
            pingpong_speed_in_rotate_units = np.rad2deg(
                pingpong_speed).astype(float) / avg_spawn_radius
    else:
        rotate_speed = float('nan')
        pingpong_speed = float('nan')
        flicker_freq = float('nan')
        rotate_speed_in_pingpong_units = float('nan')
        pingpong_speed_in_rotate_units = float('nan')
        print(f"WARNING: Stimuli generation parameters not found in {experiment_dir}.")

    # Populate a row of pandas dataframe with the summary statistics matched with stimuli generation parameters
    experiment_analysis_summary['rotate_speed'] = rotate_speed
    experiment_analysis_summary['pingpong_speed'] = pingpong_speed
    experiment_analysis_summary['flicker_freq'] = flicker_freq
    experiment_analysis_summary['rotate_speed_in_pingpong_units'] = rotate_speed_in_pingpong_units
    experiment_analysis_summary['pingpong_speed_in_rotate_units'] = pingpong_speed_in_rotate_units

    experiment_analysis_summary_pd = pd.Series(experiment_analysis_summary)

    return experiment_analysis_summary_pd

def main():
    print("WARNING: This script currently only works for experiments that used the stimuli "
          "with rotation and pingpong generation method.")
    
    # This is to mainly suppress lowerlevel logging messages
    # So in this script, only use prints!!! This is okay because
    # this script is never meant to be imported and will be used
    # in a bespoke manner.
    logging.basicConfig(level=logging.CRITICAL)

    config_args = tyro.cli(DumpMultiExperimentAnalysesConfig)

    list_of_experiment_analysis_summaries = []

    # Go through each experiment directory  and analyze
    # the experiment data using the AnalyzeExperimentData class
    for experiment_dir in tqdm(
        config_args.experiment_dirs,
        desc="Top-level directories",
        position=0):
        # First check if it as directly an experiment directory
        # i.e., it contains experiment_config_args.pkl
        if experiment_dir.is_dir() and (
            experiment_dir / 'experiment_config_args.pkl').exists():
            list_of_experiment_analysis_summaries.append(
                analyze_single_experiment(experiment_dir))
            continue

        # Otherwise, go one-level deep and do the same
        for experiment_subdir in tqdm(
            experiment_dir.iterdir(),
            desc="Sub-directories",
            position=1):
            if experiment_subdir.is_dir() and (
                experiment_subdir / 'experiment_config_args.pkl').exists():
                list_of_experiment_analysis_summaries.append(
                    analyze_single_experiment(experiment_subdir))
                continue

    # Create a pandas dataframe from the list of pandas series
    experiment_analysis_summaries_pd = pd.concat(
        list_of_experiment_analysis_summaries, axis=1).T
    
    # Dump the dataframes so that further analyses can be done in a separate script!!!
    # TODO: may add a feature to cache dataframes?

    # Create the output directory if it doesn't exist
    config_args.dump_dir.mkdir(parents=True, exist_ok=True)
    time_now_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Flat file
    experiment_analysis_summaries_pd.to_csv(
        config_args.dump_dir / f'experiment_summaries_{time_now_str}.csv')

    # Excel
    experiment_analysis_summaries_pd.to_excel(
        config_args.dump_dir / f'experiment_summaries_{time_now_str}.xlsx')

    # And a pickle
    experiment_analysis_summaries_pd.to_pickle(
        config_args.dump_dir / f'experiment_summaries_{time_now_str}.pkl')

    print("Analyzed each experiment in given directories. "
          f"Summaries saved to {config_args.dump_dir} (Time: {time_now_str}).")

if __name__ == "__main__":
    main()