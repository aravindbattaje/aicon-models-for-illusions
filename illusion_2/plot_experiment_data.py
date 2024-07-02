# Author: Aravind Battaje

import sys

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Tuple, Set
from pathlib import Path
import re

import numpy as np
from matplotlib import pyplot as plt

import logging

import tyro
import pickle

# NOTE: Currently, this is a premature script. 
# It is not made generic enough to be used for any experiment data.

@dataclass(frozen=True)
class ArgsConfig:
    """Plot experiment data, given a directory containing experiment data"""

    experiment_dir: tyro.conf.Positional[Path]
    """Path to the experiment directory. """

    only_aggregate_plots: bool = False
    """Only plot the aggregate plots. """

    noise_floor_epsilon: Optional[float] = 2.5e-4
    """Noise floor epsilon for power shift calculation. """

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(message)s')
    args = tyro.cli(ArgsConfig)

    # Get object luminance filter data
    object_luminance_data_files = list(args.experiment_dir.glob(
        'object_luminance_filter_states_*.pkl'))
    object_luminance_data_files.sort(key=lambda x: int(re.split(r"(\d+)", x.stem)[-2]))

    if len(object_luminance_data_files) == 0:
        logging.error("No object luminance data files found in the experiment directory.")
        sys.exit(1)

    # Assemble data into arrays of size (num_steps, num_objects, ...)
    luminance_means = []
    luminance_covs = []
    luminance_gt = []
    for object_luminance_data_file in object_luminance_data_files:
        with open(object_luminance_data_file, 'rb') as f:
            object_luminance_data = pickle.load(f)
        
        # Get the data for this step
        this_step_luminance_means = object_luminance_data['state_means'][:, 0]
        this_step_luminance_covs = object_luminance_data['state_covs'][:, 0, 0]
        this_step_luminance_gts = object_luminance_data['luminances_gt']
        assert this_step_luminance_means.shape == this_step_luminance_gts.shape

        # Append to the list
        luminance_means.append(this_step_luminance_means)
        luminance_covs.append(this_step_luminance_covs)
        luminance_gt.append(this_step_luminance_gts)

    # Convert to numpy arrays
    luminance_means = np.array(luminance_means)
    luminance_covs = np.array(luminance_covs)
    luminance_gt = np.array(luminance_gt)

    # HACK: For now, also assuming that stimulus is static for first
    # half of the sequence and then moves for the second half
    logging.warning(
        "Assuming that stimulus is static for first half"
        " of the sequence and then moves for the second half.")

    if not args.only_aggregate_plots:
        # Basic plot of luminance means (vs ground truth)
        fig, axes = plt.subplots(luminance_means.shape[1], 1, figsize=(10, 10))
        time_axis = np.arange(luminance_means.shape[0]) / 60 # frames to seconds
        for i in range(luminance_means.shape[1]):
            # First plot a gray background for the static stimulus
            axes[i].axvspan(0, np.max(time_axis) / 2, facecolor='gray', alpha=0.2)
            axes[i].text(
                0.05, 0.95, 'Stimulus not moving', transform=axes[i].transAxes,
                fontsize=12, verticalalignment='top', color='gray')
            
            # Then plot the luminance means with confidence
            axes[i].plot(time_axis, luminance_means[:, i], label='Estimate', color='blue')
            axes[i].fill_between(
                time_axis, luminance_means[:, i] - np.sqrt(luminance_covs[:, i]),
                luminance_means[:, i] + np.sqrt(luminance_covs[:, i]), alpha=0.2,
                color='blue')
            
            # Finally, plot the ground truth
            axes[i].plot(time_axis, luminance_gt[:, i], label='Ground Truth', color='orange')

            axes[i].set_title(f'Object {i}')
            axes[i].set_ylabel('Luminance (normalized)')
            axes[i].set_xlabel('Time (s)')
            axes[i].legend()
            axes[i].label_outer()
        # # Share x-axis
        # for ax in axes.flat:
        #     ax.label_outer()

        fig.suptitle('Object Luminance Filter States over time')
        fig_manager = plt.get_current_fig_manager()
        fig_manager.set_window_title(f'Experiment: {args.experiment_dir.name}')

    # Plot the frequency spectrum of the luminance means (vs ground truth)
    freq_axis = np.fft.rfftfreq(luminance_means.shape[0] // 2, d=1/60) # in Hz
    if not args.only_aggregate_plots:
        fig, axes = plt.subplots(luminance_means.shape[1], 2, figsize=(10, 10))

    # Variables to store accumulations of FFTs for one aggregate plot later
    acc_pow_luminance_means_static_fft = np.zeros(freq_axis.shape)
    acc_pow_luminance_means_moving_fft = np.zeros(freq_axis.shape)
    acc_pow_luminance_gt_static_fft = np.zeros(freq_axis.shape)
    acc_pow_luminance_gt_moving_fft = np.zeros(freq_axis.shape)

    for i in range(luminance_means.shape[1]):
        # Separate the static and moving stimulus data
        luminance_means_static = luminance_means[:luminance_means.shape[0] // 2, i]
        luminance_means_moving = luminance_means[luminance_means.shape[0] // 2:, i]
        luminance_gt_static = luminance_gt[:luminance_gt.shape[0] // 2, i]
        luminance_gt_moving = luminance_gt[luminance_gt.shape[0] // 2:, i]

        # Find the frequency spectrum of the luminance means and ground truth
        luminance_means_static_fft = np.fft.rfft(luminance_means_static)
        luminance_means_moving_fft = np.fft.rfft(luminance_means_moving)
        luminance_gt_static_fft = np.fft.rfft(luminance_gt_static)
        luminance_gt_moving_fft = np.fft.rfft(luminance_gt_moving)

        # Magnitude of the FFTs, marginalizing over the phase
        pow_luminance_means_static_fft = (
                np.abs(luminance_means_static_fft) / luminance_means_static_fft.shape[0])**2
        pow_luminance_means_moving_fft = (
            np.abs(luminance_means_moving_fft) / luminance_means_moving_fft.shape[0])**2
        pow_luminance_gt_static_fft = (
            np.abs(luminance_gt_static_fft) / luminance_gt_static_fft.shape[0])**2
        pow_luminance_gt_moving_fft = (
            np.abs(luminance_gt_moving_fft) / luminance_gt_moving_fft.shape[0])**2
        
        # Apply noise floor epsilon normalization
        pow_luminance_means_static_fft += args.noise_floor_epsilon
        pow_luminance_means_static_fft /= np.max(pow_luminance_means_static_fft)
        pow_luminance_means_moving_fft += args.noise_floor_epsilon
        pow_luminance_means_moving_fft /= np.max(pow_luminance_means_moving_fft)
        pow_luminance_gt_static_fft += args.noise_floor_epsilon
        pow_luminance_gt_static_fft /= np.max(pow_luminance_gt_static_fft)
        pow_luminance_gt_moving_fft += args.noise_floor_epsilon
        pow_luminance_gt_moving_fft /= np.max(pow_luminance_gt_moving_fft)

        # Accumulate the FFTs for one aggregate plot later
        acc_pow_luminance_means_static_fft += pow_luminance_means_static_fft
        acc_pow_luminance_means_moving_fft += pow_luminance_means_moving_fft
        acc_pow_luminance_gt_static_fft += pow_luminance_gt_static_fft
        acc_pow_luminance_gt_moving_fft += pow_luminance_gt_moving_fft

        if not args.only_aggregate_plots:
            # Plot the frequency spectrum, static stimulus
            axes[i, 0].plot(freq_axis, pow_luminance_means_static_fft, label='Estimate (mean)', color='blue')
            axes[i, 0].plot(freq_axis, pow_luminance_gt_static_fft, label='Ground Truth', color='orange')
            axes[i, 0].set_title(f'Stimulus not moving') if i == 0 else None
            axes[i, 0].set_ylabel(f'Power, object {i}')
            axes[i, 0].set_xlabel('Frequency (Hz)')
            axes[i, 0].set_xlim([0, 3]) # HACK: Hardcoded, upto 3 Hz
            axes[i, 0].legend()
            axes[i, 0].label_outer()

            # Plot the frequency spectrum, moving stimulus
            axes[i, 1].plot(freq_axis, pow_luminance_means_moving_fft, label='Estimate (mean)', color='blue')
            axes[i, 1].plot(freq_axis, acc_pow_luminance_gt_moving_fft, label='Ground Truth', color='orange')
            axes[i, 1].set_title(f'Stimulus moving') if i == 0 else None
            axes[i, 1].set_ylabel(f'Power, object {i}')
            axes[i, 1].set_xlabel('Frequency (Hz)')
            axes[i, 1].set_xlim([0, 3])
            axes[i, 1].legend()
            axes[i, 1].label_outer()

    if not args.only_aggregate_plots:
        fig.suptitle('Object Luminance Filter States Frequency Spectrum')
        fig_manager = plt.get_current_fig_manager()
        fig_manager.set_window_title(f'Experiment: {args.experiment_dir.name}')

    # Plot the aggregate frequency spectrum of the luminance means (vs ground truth)
    # The magnitude of the FFTs are averaged over the number of objects
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].plot(
        freq_axis, 
        acc_pow_luminance_means_static_fft/luminance_means.shape[1], label='Estimate (mean)', color='blue')
    axes[0].plot(
        freq_axis, 
        acc_pow_luminance_gt_static_fft/luminance_means.shape[1], label='Ground Truth', color='orange')
    axes[0].axvline(
        x=freq_axis[np.argmax(acc_pow_luminance_gt_static_fft)], 
        color='gray', linestyle='--', label='Peak (GT)')
    axes[0].set_title(f'Stimulus not moving')
    axes[0].set_ylabel(f'Power')
    axes[0].set_xlabel('Frequency (Hz)')
    axes[0].set_xlim([0, 3])
    axes[0].legend()

    axes[1].plot(
        freq_axis, 
        acc_pow_luminance_means_moving_fft/luminance_means.shape[1], label='Estimate (mean)', color='blue')
    axes[1].plot(
        freq_axis,
        acc_pow_luminance_gt_moving_fft/luminance_means.shape[1], label='Ground Truth', color='orange')
    axes[1].axvline(
        x=freq_axis[np.argmax(acc_pow_luminance_gt_moving_fft)], 
        color='gray', linestyle='--', label='Peak (GT)')
    axes[1].set_title(f'Stimulus moving')
    axes[1].set_ylabel(f'Power')
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_xlim([0, 3])
    axes[1].legend()

    fig.suptitle('Aggregated Object Luminance Filter States Frequency Spectrum')
    fig_manager = plt.get_current_fig_manager()
    fig_manager.set_window_title(f'Experiment: {args.experiment_dir.name}')

    plt.show()


if __name__ == '__main__':
    main()