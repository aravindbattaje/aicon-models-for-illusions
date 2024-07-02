# Author: Aravind Battaje

from dataclasses import dataclass
import tyro
from typing import Optional
from pathlib import Path

import logging
import re
import pickle
import numpy as np

@dataclass(frozen=True)
class AnalyzeExperimentDataConfig:
    """Produce summary statistics for experiment data."""

    experiment_dir: tyro.conf.Positional[Path]
    """Path to the experiment directory. """

    noise_floor_epsilon: Optional[float] = 2.5e-4
    """Noise floor epsilon for power shift calculation. """

class AnalyzeExperimentData:
    def __init__(self, config_args: AnalyzeExperimentDataConfig):
        self.config_args = config_args

    def run(self):
        # Get object luminance filter data
        object_luminance_data_files = list(self.config_args.experiment_dir.glob(
            'object_luminance_filter_states_*.pkl'))
        object_luminance_data_files.sort(
            key=lambda x: int(re.split(r"(\d+)", x.stem)[-2]))
        
        if len(object_luminance_data_files) == 0:
            logging.error(
                "No object luminance data files found in the experiment directory: "
                f"{self.config_args.experiment_dir}")
            return None
        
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
            # assert this_step_luminance_covs.shape[0] == this_step_luminance_gts.shape[0]

            # Append to the list
            luminance_means.append(this_step_luminance_means)
            luminance_covs.append(this_step_luminance_covs)
            luminance_gt.append(this_step_luminance_gts)

        # Convert to numpy arrays
        luminance_means = np.array(luminance_means)
        luminance_covs = np.array(luminance_covs)
        luminance_gt = np.array(luminance_gt)

        # HACK: For now, assuming that stimulus is static for first
        # half of the sequence and then moves for the second half
        logging.warning(
            "Assuming that stimulus is static for first half"
            " of the sequence and then moves for the second half.")
        
        freq_range = np.fft.rfftfreq(luminance_means.shape[0] // 2, d=1/60) # in Hz

        # Variables to store accumulations of FFTs
        acc_pow_luminance_means_static_fft = np.zeros(freq_range.shape)
        acc_pow_luminance_means_moving_fft = np.zeros(freq_range.shape)
        acc_pow_luminance_gt_static_fft = np.zeros(freq_range.shape)
        acc_pow_luminance_gt_moving_fft = np.zeros(freq_range.shape)

        for i in range(luminance_means.shape[1]):
            # Separate the static and moving stimulus data
            luminance_means_static = luminance_means[:luminance_means.shape[0] // 2, i]
            luminance_means_moving = luminance_means[luminance_means.shape[0] // 2:, i]
            luminance_gt_static = luminance_gt[:luminance_gt.shape[0] // 2, i]
            luminance_gt_moving = luminance_gt[luminance_gt.shape[0] // 2:, i]
            # luminance_covs_static = luminance_covs[:luminance_covs.shape[0] // 2, i]
            # luminance_covs_moving = luminance_covs[luminance_covs.shape[0] // 2:, i]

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
            pow_luminance_means_static_fft += self.config_args.noise_floor_epsilon
            pow_luminance_means_static_fft /= np.max(pow_luminance_means_static_fft)
            pow_luminance_means_moving_fft += self.config_args.noise_floor_epsilon
            pow_luminance_means_moving_fft /= np.max(pow_luminance_means_moving_fft)
            pow_luminance_gt_static_fft += self.config_args.noise_floor_epsilon
            pow_luminance_gt_static_fft /= np.max(pow_luminance_gt_static_fft)
            pow_luminance_gt_moving_fft += self.config_args.noise_floor_epsilon
            pow_luminance_gt_moving_fft /= np.max(pow_luminance_gt_moving_fft)

            # Accumulate the FFTs for one aggregate plot later
            acc_pow_luminance_means_static_fft += pow_luminance_means_static_fft
            acc_pow_luminance_means_moving_fft += pow_luminance_means_moving_fft
            acc_pow_luminance_gt_static_fft += pow_luminance_gt_static_fft
            acc_pow_luminance_gt_moving_fft += pow_luminance_gt_moving_fft

        # Compute the "power shift"
        power_shift_static = (
            acc_pow_luminance_means_static_fft / acc_pow_luminance_gt_static_fft)
        power_shift_moving = (
            acc_pow_luminance_means_moving_fft / acc_pow_luminance_gt_moving_fft)
        
        # Limit freqencies to 5 Hz, because at high flicker frequencies
        # needless small blips (harmonics?) will occur even in the static case
        freq_range = freq_range[freq_range <= 5]
        power_shift_static = power_shift_static[:len(freq_range)]
        power_shift_moving = power_shift_moving[:len(freq_range)]

        # Sanity check: power shift in the static version should be nearly 1
        static_power_shift_out_of_tolerance = False
        if not np.allclose(power_shift_static, 1, atol=1e-1):
            logging.warning(
                "Power shift in the static version is not close to 1: "
                f"{np.mean(power_shift_static) = }")
            static_power_shift_out_of_tolerance = True
        
        # Compute summaries from the power shift in the moving version
        if np.allclose(power_shift_moving, 1, atol=1e-1):
            # If power shift in moving case is nearly unity,
            # then power shift numbers don't really make much sense
            # So set them to nominal values
            power_shift_at_power_shift_peak = 1.0
            frequency_at_power_shift_peak = freq_range[
                np.argmax(acc_pow_luminance_gt_moving_fft)] # GT peak frequency
        else:
            power_shift_at_power_shift_peak = np.max(power_shift_moving)
            frequency_at_power_shift_peak = freq_range[np.argmax(power_shift_moving)]

        logging.info(
            f"Power shift at peak: {power_shift_at_power_shift_peak}")
        logging.info(
            f"Frequency at peak: {frequency_at_power_shift_peak}")
        logging.info(
            f"Static power shift out of tolerance: {static_power_shift_out_of_tolerance}")
        
        # TODO summary statistics from covs
        
        # return (
        #     power_shift_at_power_shift_peak,
        #     frequency_at_power_shift_peak,
        #     static_power_shift_out_of_tolerance)
        return {
            'power_shift_at_power_shift_peak': power_shift_at_power_shift_peak,
            'frequency_at_power_shift_peak': frequency_at_power_shift_peak,
            'static_power_shift_out_of_tolerance': static_power_shift_out_of_tolerance
        }

        
        
if __name__ == '__main__':
    logging.basicConfig(
            level=logging.INFO,
            format='[%(levelname)s] %(message)s')
    
    config = tyro.cli(AnalyzeExperimentDataConfig)
    analyze_experiment_data = AnalyzeExperimentData(config)
    analyze_experiment_data.run()