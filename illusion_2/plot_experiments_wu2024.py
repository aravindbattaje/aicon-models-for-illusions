# Author: Aravind Battaje

from dataclasses import dataclass
import tyro
from pathlib import Path
from typing import Optional, Tuple

import logging

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

@dataclass(frozen=True)
class PlotMultipleWu2024ExperimentData:
    """Plot experiment summaries from multiple experiments (square variant only!)."""

    experiment_summary_file: tyro.conf.Positional[Path]
    """Path to the pickled pandas DataFrame containing experiment summaries."""

    plot_output_dir: Optional[Path] = None
    """Output directory for plots. A folder with 
    the same name as the experiment_summary_file 
    will be created within this directory."""

    create_dir_anyway: bool = False
    """If True, create the output directory even if it already exists."""

    only_positive_rotations: bool = False
    """If True, only consider positive rotation speeds.
    If there are negative rotations speeds in the experiment summary,
    then convert them to positive rotation speeds by taking the absolute value.
    When there are already existing positive rotation speeds of
    the same value, then the average of the two is taken!"""

    cap_estimates: bool = True
    """If False, do not cap the estimates in the summary
    to reasonable (sometimes hardcoded) values. This is simply
    to prevent outliers from skewing the plots."""

    mask_static_power_shift_out_of_tolerance: bool = False
    """If True, mask the heatmap where the static power shift is out of tolerance.
    Static is refering to the static phase of the stimuli (before the moving phase).
    During the static phase, the power shift should be unity. But some times stimuli
    generation may be messed up or the split between static and dynamic might not 
    be done properly. This flag is helpful in such cases."""

    reduced_plot_chosen_speeds : Tuple[float, float] = (0.3, 90)
    """To produce a plot similar to Wu 2024 (exp. 2a), you need to choose speeds
    from the experiments. The values closest to the chosen speeds will be used.
    The first value is the walking speed and the second value is the rotation speed."""

    extra_plot_info: str = ""
    """Extra information to be added to the plot title."""

def main(config_args: PlotMultipleWu2024ExperimentData):
    # Get the experiment summary DataFrame
    try:
        experiment_summary : pd.DataFrame = pd.read_pickle(
            config_args.experiment_summary_file)
        # Check if experiment_summary has a fundamental column
        if 'flicker_freq' not in experiment_summary:
            raise ValueError("Experiment summary does not have a 'flicker_freq' column. "
                             "This maybe a wrong pkl file!")
        
        # Convert the required columns to float (if not already)
        experiment_summary['flicker_freq'] = experiment_summary['flicker_freq'].astype(float)
        experiment_summary['walking_speed'] = experiment_summary['walking_speed'].astype(float)
        experiment_summary['rotate_speed'] = experiment_summary['rotate_speed'].astype(float)
        experiment_summary['power_shift_at_power_shift_peak'] = experiment_summary['power_shift_at_power_shift_peak'].astype(float)
        experiment_summary['frequency_at_power_shift_peak'] = experiment_summary['frequency_at_power_shift_peak'].astype(float)
    except Exception as e:
        logging.error("Error reading experiment summary file")
        logging.error(e)
        if config_args.experiment_summary_file.suffix != '.pkl':
            logging.error("Make sure to provide pkl file!")
        return None
    
    # Create the output directory, but complain if it already exists
    if config_args.plot_output_dir is not None:
        output_dir = config_args.plot_output_dir / config_args.experiment_summary_file.stem
    else:
        output_dir = config_args.experiment_summary_file.parent / config_args.experiment_summary_file.stem
    
    if output_dir.exists() and not config_args.create_dir_anyway:
        logging.error(f"Output directory already exists: {output_dir}")
        return None
    output_dir.mkdir(parents=True, exist_ok=config_args.create_dir_anyway)

    # Verify if flicker_freq (which is the actual frequency of stimuli) is non-zero
    if not (experiment_summary['flicker_freq'] > 0).all():
        logging.error("zero flicker_freq found in experiment_summary!"
                      "This is not expected. Check the experiment_summary file.")
        logging.info(experiment_summary['flicker_freq'].describe())
        return None
    
    # If only_positive_rotations is True, then convert power shift
    # and perceived flicker frequency to correspond to a positive rotation speed
    if config_args.only_positive_rotations:
        logging.warning("All negative rotation speeds will be converted to positive rotation speeds!")
        logging.info("When there are already existing positive rotation speeds of the same value, "
                     "then the average of the two is taken.")
        
        # Group by flicker_freq and walking_speed. If in each group there are negative
        # rotation speeds, then turn them to into positive rotation speeds.
        def convert_negative_rotation_speeds(group):
            if (group['rotate_speed'] < 0).any():
                group['rotate_speed'] = group['rotate_speed'].abs()
            return group
        experiment_summary = experiment_summary.groupby(
            ['flicker_freq', 'walking_speed']).apply(
                convert_negative_rotation_speeds).reset_index(drop=True)
        
        # If there are multiple rotations speeds for the same flicker_freq and
        # walking_speed, then take the average of the power shift and perceived
        # flicker frequency
        def average_quantities_over_rotations(group):
            if len(group) > 1:
                group['power_shift_at_power_shift_peak'] = group['power_shift_at_power_shift_peak'].mean()
                group['frequency_at_power_shift_peak'] = group['frequency_at_power_shift_peak'].mean()
                
                # logical or operation for static_power_shift_out_of_tolerance
                group['static_power_shift_out_of_tolerance'] = group['static_power_shift_out_of_tolerance'].any()
                
                # Just one row for the group
                group = group.iloc[[0]]

            return group
            
        experiment_summary = experiment_summary.groupby(
            ['flicker_freq', 'walking_speed', 'rotate_speed']).apply(
                average_quantities_over_rotations).reset_index(drop=True)
        
        # Check if there are any negative rotation speeds
        if (experiment_summary['rotate_speed'] < 0).any():
            logging.error("Negative rotation speeds found in experiment_summary!"
                        "This is not expected. Check the experiment_summary file.")
            logging.info(experiment_summary['rotate_speed'].describe())
            return None

    # Calculate "final" = values that will be plotted
    experiment_summary['power_shift_at_power_shift_peak_final'] = experiment_summary[
        'power_shift_at_power_shift_peak']
    experiment_summary['inv_freq_shift_final'] = (
        experiment_summary['frequency_at_power_shift_peak'] / 
        experiment_summary['flicker_freq'])
    
    # Cap the estimates to reasonable values, if necessary
    POWER_SHIFT_CAP_MAX = 150
    INV_FREQ_SHIFT_CAP_MAX = 2.0
    if config_args.cap_estimates:
        experiment_summary['power_shift_at_power_shift_peak_final'] = (
            experiment_summary['power_shift_at_power_shift_peak_final'].clip(
                upper=POWER_SHIFT_CAP_MAX))
        experiment_summary['inv_freq_shift_final'] = (
            experiment_summary['inv_freq_shift_final'].clip(
                upper=INV_FREQ_SHIFT_CAP_MAX))
        
    # Round the X- and Y-axes columns to 2 decimal places before grouping
    experiment_summary['rotate_speed'] = experiment_summary['rotate_speed'].round(2)
    experiment_summary['walking_speed'] = experiment_summary['walking_speed'].round(2)

    # HACK: Sometimes precision of flicker frequency can be a problem
    experiment_summary['flicker_freq'] = experiment_summary['flicker_freq'].round(5)

    # Group by flicker_freq and plot!!
    experiment_summary_grouped = experiment_summary.groupby('flicker_freq')
    for flicker_freq, group in experiment_summary_grouped:
        logging.info(f"Plotting for flicker_freq: {flicker_freq} (#experiments: {len(group)}).")
        
        fig, ax = plt.subplots(1, 2, figsize=(18, 9))

        # Compute the mask table if required
        if config_args.mask_static_power_shift_out_of_tolerance:
            mask_table = group.pivot(
                index='walking_speed',
                columns='rotate_speed',
                values='static_power_shift_out_of_tolerance')
        else:
            mask_table = None

        # Power shift at power shift peak      
        heatmap_table = group.pivot(
                index='walking_speed',
                columns='rotate_speed',
                values='power_shift_at_power_shift_peak_final')
        sns.heatmap(
            np.log(heatmap_table),
            ax=ax[0], 
            square=True,
            vmin=0,
            vmax=(np.log(POWER_SHIFT_CAP_MAX) if config_args.cap_estimates else None),
            robust=True, # if no-cap, be resistant to outliers
            cmap='mako', cbar_kws={'label': r'$\log_e$(Power shift)'},
            mask=mask_table,
            )
        ax[0].set_title(f"Peak power shift")
        ax[0].set_xlabel('Rotation speed (deg/s)')
        ax[0].set_ylabel('Walking speed (width/s)')
        ax[0].set_yticklabels(
            ax[0].get_yticklabels(),
            rotation=0) # rotate y-axis labels
        ax[0].invert_yaxis() # flip y-axis as this is an image
        
        # Inverse frequency shift
        heatmap_table = group.pivot(
                index='walking_speed',
                columns='rotate_speed',
                values='inv_freq_shift_final')
        sns.heatmap(
            heatmap_table,
            ax=ax[1], 
            square=True,
            vmin=0,
            vmax=(INV_FREQ_SHIFT_CAP_MAX if config_args.cap_estimates else None),
            robust=True, # if no-cap, be resistant to outliers
            cmap='mako_r', cbar_kws={'label': 'Inverse frequency shift'},
            mask=mask_table,
            )
        ax[1].set_title(
            "Inverse frequency (at peak power) shift $\\approx f_{perceived} / f_{actual}$")
        ax[1].set_xlabel('Rotation speed (deg/s)')
        ax[1].set_ylabel('Walking speed (width/s)')
        ax[1].set_yticklabels(
            ax[1].get_yticklabels(),
            rotation=0)
        ax[1].invert_yaxis()
        
        fig.suptitle(f"Stimuli actual flicker frequency: {flicker_freq:.3f} Hz"
                     f"\n{config_args.extra_plot_info}")

        # NOTE with tight layout, some times the X-axis labels are cut off!
        # plt.tight_layout()

        # Save the plot
        plot_filename = output_dir / f'flicker_freq_{flicker_freq:.3f}.png'
        plt.savefig(plot_filename)

        # Close the plot
        plt.close(fig)

        # region - plots marginalized ###########################################

        # Another "view" into the data is to plot the power shift at the peak
        # for different walking and different rotation speeds.
        # This is simply looking at the heat map from two different angles,
        # as separate plots.

        fig_marginals, ax_marginals = plt.subplots(1, 2, figsize=(18, 9))

        # First, over randomwalk speeds (X-axis is randomwalk speed)
        rotation_speeds = group['rotate_speed'].unique()
        rotation_speeds.sort()

        # Power shift at power shift peak for all rotation_speeds
        sns.lineplot(
            x='walking_speed',
            y='power_shift_at_power_shift_peak_final',
            hue='rotate_speed',
            data=group,
            ax=ax_marginals[0],
            palette='mako')
        ax_marginals[0].set_title(
            f"Peak power shift for different rotation speeds")
        ax_marginals[0].set_xlabel('Walking speed (width/s)')
        ax_marginals[0].set_ylabel('Power shift')
        ax_marginals[0].set_ylim(1, 100)
        ax_marginals[0].set_yscale('log')   

        # Second, over rotation speeds (X-axis is rotation speed)
        walking_speeds = group['walking_speed'].unique()
        walking_speeds.sort()        

        # Power shift at power shift peak for all walking_speeds
        sns.lineplot(
            x='rotate_speed',
            y='power_shift_at_power_shift_peak_final',
            hue='walking_speed',
            data=group,
            ax=ax_marginals[1],
            palette='rocket')
        ax_marginals[1].set_title(
            f"Peak power shift for different randomwalk speeds")
        ax_marginals[1].set_xlabel('Rotation speed (deg/s)')
        ax_marginals[1].set_ylabel('Power shift')
        ax_marginals[1].set_ylim(1, 100)
        ax_marginals[1].set_yscale('log')

        fig_marginals.suptitle(
            f"Stimuli actual flicker frequency: {flicker_freq:.3f} Hz"
            f"\n{config_args.extra_plot_info}")

        plt.tight_layout()

        plt.savefig(
            output_dir /
            f'flicker_freq_{flicker_freq:.3f}_power_shift_marginalized.png')
        
        plt.close(fig_marginals)

        # endregion - plots marginalized ########################################

    # region - reduced plot similar to Wu 2024 ##################################
    # Ready for publication
    plt.rcParams.update({
        'font.family': 'serif',
        # 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif', 'serif'],
        'font.serif': ['Helvetica', 'Arial', 'DejaVu Sans', 'sans-serif'],
        'font.size': 30,
        'axes.titlesize': 30,
        'axes.labelsize': 30,
        'xtick.labelsize': 30,
        'ytick.labelsize': 30,
        'figure.titlesize': 30,
        'lines.linewidth': 5,
        'axes.linewidth': 1.5,
        'xtick.major.width': 4.5,
        'ytick.major.width': 4.5,
        'xtick.minor.width': 1.5,
        'ytick.minor.width': 1.5,
        'figure.dpi': 300
    })

    # Group by flicker_freq and plot!!
    experiment_summary_grouped = experiment_summary.groupby('flicker_freq')
    for flicker_freq, group in experiment_summary_grouped:
        logging.info(f"Plotting reduced plot for flicker_freq: {flicker_freq} (#experiments: {len(group)}).")
        
        # Choose the closest walking and rotation speeds to the chosen speeds
        unique_walking_speeds = group['walking_speed'].unique()
        unique_rotate_speeds = group['rotate_speed'].unique()

        def closest_speed(speeds, chosen_speed):
            return speeds[np.argmin(np.abs(speeds - chosen_speed))]
        
        chosen_walking_speed = closest_speed(unique_walking_speeds, config_args.reduced_plot_chosen_speeds[0])
        chosen_rotate_speed = closest_speed(unique_rotate_speeds, config_args.reduced_plot_chosen_speeds[1])

        # Get the data for the chosen walking and rotation speeds
        reduced_walking_speed_data = group[
            (group['walking_speed'] == chosen_walking_speed) &
            (group['rotate_speed'] == 0.)]
        reduced_rotate_speed_data = group[
            (group['walking_speed'] == 0.) &
            (group['rotate_speed'] == chosen_rotate_speed)]
        stationary_data = group[
            (group['walking_speed'] == 0.) &
            (group['rotate_speed'] == 0.)]
        
        if len(reduced_walking_speed_data) == 0:
            logging.warning(f"Reduced plot: No data found for walking speed: {chosen_walking_speed} and rotation speed: 0.")
            logging.warning(f"Skipping reduced plot!")
            continue
        if len(reduced_rotate_speed_data) == 0:
            logging.warning(f"Reduced plot: No data found for walking speed: 0 and rotation speed: {chosen_rotate_speed}.")
            logging.warning(f"Skipping reduced plot!")
            continue
        if len(stationary_data) == 0:
            logging.warning(f"Reduced plot: No data found for stationary stimuli.")
            logging.warning(f"Skipping reduced plot!")
            continue

        # Plot the reduced plot (single subplot)
        # UNIFORM PLOT SETTINGS: Fixed dimensions to ensure consistency across all plots
        # Main plot area width, height in inches
        PLOT_WIDTH = 10.0
        PLOT_HEIGHT = 10.0
        # Legend width in inches (reserved space on the right)
        LEGEND_WIDTH = PLOT_WIDTH / 2.0
        # Total figure width
        TOTAL_WIDTH = PLOT_WIDTH + LEGEND_WIDTH
        
        fig_reduced, ax_reduced = plt.subplots(1, 1, figsize=(TOTAL_WIDTH, PLOT_HEIGHT))

        # Power shifts
        ax_reduced.scatter(
            ['Stationary', 'Translating', 'Rotating'],
            [stationary_data['power_shift_at_power_shift_peak_final'].values[0],
             reduced_walking_speed_data['power_shift_at_power_shift_peak_final'].values[0],
             reduced_rotate_speed_data['power_shift_at_power_shift_peak_final'].values[0]],
            marker='D',
            s=300,
            color='#2a4d69',
            edgecolors='white',
            linewidths=2,
            zorder=3)
        # ax_reduced.set_title(f"Peak power shift")
        ax_reduced.set_ylabel('Peak power shift')
        ax_reduced.set_ylim(0.75, 10)
        ax_reduced.set_yscale('log')
        
        # Adjust subplot to ensure consistent spacing with other plots (no legend, but same layout)
        plt.subplots_adjust(right=PLOT_WIDTH/TOTAL_WIDTH)
        
        # Add arrow to indicate stronger silencing (flipped direction compared to choi2014)
        # Position arrow on the left side of the y-axis
        ax_reduced.annotate('', xy=(-0.18, 0.8), xytext=(-0.18, 0.2),
                   xycoords='axes fraction', textcoords='axes fraction',
                   arrowprops=dict(arrowstyle='->', lw=3, color='black'))
        ax_reduced.text(-0.2, 0.5, 'Stronger silencing', 
               rotation=90, va='center', ha='center',
               transform=ax_reduced.transAxes, fontsize=24)

        # Don't use tight_layout as we've manually adjusted the subplot
        # plt.tight_layout()

        plt.savefig(
            output_dir /
            f'wu2024-flicker_freq_{flicker_freq:.3f}_reduced_plot.pdf')
        
        plt.close(fig_reduced)

    # endregion - reduced plot similar to Wu 2024 ############################

    


if __name__ == '__main__':
    logging.basicConfig(
            level=logging.INFO,
            format='[%(levelname)s] %(message)s')
    
    config_args = tyro.cli(PlotMultipleWu2024ExperimentData)
    main(config_args)    
