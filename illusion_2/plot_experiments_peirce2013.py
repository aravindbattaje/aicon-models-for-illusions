# Author: Aravind Battaje

from dataclasses import dataclass
import tyro
from pathlib import Path
from typing import Optional, Tuple

import logging

import numpy as np
import pandas as pd

# import matplotlib
# matplotlib.use('Agg')  # Use the Agg backend because sometimes there is a weird Tk issue

import matplotlib.pyplot as plt
import seaborn as sns

@dataclass(frozen=True)
class PlotMultiplePeirce2013ExperimentData:
    """Plot experiment summaries from multiple experiments (pure rotation with different speeds only!)."""

    experiment_summary_file: tyro.conf.Positional[Path]
    """Path to the pickled pandas DataFrame containing experiment summaries."""

    plot_output_dir: Optional[Path] = None
    """Output directory for plots. A folder with 
    the same name as the experiment_summary_file 
    will be created within this directory."""

    create_dir_anyway: bool = False
    """If True, create the output directory even if it already exists."""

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

    reduced_plot_chosen_speeds: Tuple[float, ...] = (30, 60, 120)
    """Speeds (in deg/s) to be plotted in a reduced plot similar to Peirce 2013.
    The speeds closest to these values will be chosen from the experiment summary.
    The last speed will be used for the MIXED speed selection type."""

    extra_plot_info: str = ""
    """Extra information to be added to the plot title."""

def main(config_args: PlotMultiplePeirce2013ExperimentData):
    # Get the experiment summary DataFrame
    try:
        # Determine the CSV file path (same name as the input file but with .csv extension)
        csv_file_path = config_args.experiment_summary_file.with_suffix('.csv')
        
        experiment_summary : pd.DataFrame = pd.read_csv(csv_file_path)
        
        # Check if experiment_summary has a fundamental column
        if 'flicker_freq' not in experiment_summary:
            raise ValueError("Experiment summary does not have a 'flicker_freq' column. "
                             "This maybe a wrong csv file!")
        
        # Convert the required columns to float (if not already)
        experiment_summary['flicker_freq'] = experiment_summary['flicker_freq'].astype(float)
        experiment_summary['speed_selection_type'] = experiment_summary['speed_selection_type'].astype(str)
        experiment_summary['speed_selection_type'] = experiment_summary['speed_selection_type'].map({
            'SpeedSelection.RANDOM_UNIFORM': 'MIXED',
            'SpeedSelection.EXTREMES': 'OPP.',}) # remap the enums to shorter strings
        experiment_summary['rotate_speed_limit'] = experiment_summary['rotate_speed_limit'].astype(float)
        experiment_summary['power_shift_at_power_shift_peak'] = experiment_summary['power_shift_at_power_shift_peak'].astype(float)
        experiment_summary['frequency_at_power_shift_peak'] = experiment_summary['frequency_at_power_shift_peak'].astype(float)
    except Exception as e:
        logging.error("Error reading experiment summary file")
        logging.error(e)
        if config_args.experiment_summary_file.suffix != '.csv':
            logging.error("Make sure to provide csv file!")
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
    experiment_summary['rotate_speed_limit'] = experiment_summary['rotate_speed_limit'].round(2)

    # HACK: Sometimes precision of flicker frequency can be a problem
    experiment_summary['flicker_freq'] = experiment_summary['flicker_freq'].round(5)

    # Group by flicker_freq and plot!!
    experiment_summary_grouped = experiment_summary.groupby('flicker_freq')
    for flicker_freq, group in experiment_summary_grouped:
        logging.info(f"Plotting for flicker_freq: {flicker_freq} (#experiments: {len(group)}).")
        
    #     fig, ax = plt.subplots(1, 2, figsize=(12, 9))

    #     # Compute the mask table if required
    #     if config_args.mask_static_power_shift_out_of_tolerance:
    #         mask_table = group.pivot(
    #             columns='speed_selection_type',
    #             index='rotate_speed_limit',
    #             values='static_power_shift_out_of_tolerance')
    #     else:
    #         mask_table = None

    #     # Power shift at power shift peak      
    #     heatmap_table = group.pivot(
    #             columns='speed_selection_type',
    #             index='rotate_speed_limit',
    #             values='power_shift_at_power_shift_peak_final')
    #     sns.heatmap(
    #         np.log(heatmap_table),
    #         ax=ax[0], 
    #         square=True,
    #         vmin=0,
    #         vmax=(np.log(POWER_SHIFT_CAP_MAX) if config_args.cap_estimates else None),
    #         robust=True, # if no-cap, be resistant to outliers
    #         cmap='mako', cbar_kws={'label': '$\log_e$(Power shift)'},
    #         mask=mask_table,
    #         )
    #     ax[0].set_title(f"Peak power shift")
    #     ax[0].set_ylabel('Rotation speed limits (deg/s)')
    #     ax[0].set_yticklabels(
    #         ax[0].get_yticklabels(),
    #         rotation=0) # rotate y-axis labels
    #     ax[0].invert_yaxis() # flip y-axis as this is an image
    #     ax[0].set_xlabel('Movement type')
    #     ax[0].set_xticklabels(
    #         ax[0].get_xticklabels(),
    #         rotation=45) # rotate x-axis labels
        
    #     # Inverse frequency shift
    #     heatmap_table = group.pivot(
    #             columns='speed_selection_type',
    #             index='rotate_speed_limit',
    #             values='inv_freq_shift_final')
    #     sns.heatmap(
    #         heatmap_table,
    #         ax=ax[1], 
    #         square=True,
    #         vmin=0,
    #         vmax=(INV_FREQ_SHIFT_CAP_MAX if config_args.cap_estimates else None),
    #         robust=True, # if no-cap, be resistant to outliers
    #         cmap='mako_r', cbar_kws={'label': 'Inverse frequency shift'},
    #         mask=mask_table,
    #         )
    #     ax[1].set_title(
    #         "Inverse frequency (at peak power) shift $\\approx f_{perceived} / f_{actual}$")
    #     ax[1].set_ylabel('Rotation speed limits (deg/s)')
    #     ax[1].set_yticklabels(
    #         ax[1].get_yticklabels(),
    #         rotation=0)
    #     ax[1].invert_yaxis()
    #     ax[1].set_xlabel('Movement type')
    #     ax[1].set_xticklabels(
    #         ax[1].get_xticklabels(),
    #         rotation=45)
        
    #     fig.suptitle(f"Stimuli actual flicker frequency: {flicker_freq:.3f} Hz"
    #                  f"\n{config_args.extra_plot_info}")

    #     # NOTE with tight layout, some times the X-axis labels are cut off!
    #     # plt.tight_layout()

    #     # Save the plot
    #     plot_filename = output_dir / f'flicker_freq_{flicker_freq:.3f}.png'
    #     plt.savefig(plot_filename)

    #     # Close the plot
    #     plt.close(fig)

        # region - plots speed selection type ###########################################

        # # Another "view" into the data is to plot the power shift at the peak
        # # for different rotation speeds grouped by speed selection type

        # fig_marginals, ax_separated = plt.subplots(1, 2, figsize=(18, 9))

        # # First, for "opposite" speed selection type
        # sns.lineplot(
        #     x='rotate_speed_limit',
        #     y='power_shift_at_power_shift_peak_final',
        #     data=group[group['speed_selection_type'] == 'OPP.'],
        #     ax=ax_separated[0],
        #     color='blue')
        # ax_separated[0].set_title(
        #     f"Peak power shift for OPP. speed selection type")
        # ax_separated[0].set_xlabel('Rotation speed limits (deg/s)')
        # ax_separated[0].set_ylabel('Power shift')
        # ax_separated[0].set_ylim(1, 100)
        # ax_separated[0].set_yscale('log')   

        # # Next for MIXED speed selection type
        # sns.lineplot(
        #     x='rotate_speed_limit',
        #     y='power_shift_at_power_shift_peak_final',
        #     data=group[group['speed_selection_type'] == 'MIXED'],
        #     ax=ax_separated[1],
        #     color='red')
        # ax_separated[1].set_title(
        #     f"Peak power shift for MIXED speed selection type")
        # ax_separated[1].set_xlabel('Rotation speed limits (deg/s)')
        # ax_separated[1].set_ylabel('Power shift')
        # ax_separated[1].set_ylim(1, 100)
        # ax_separated[1].set_yscale('log')

        # fig_marginals.suptitle(
        #     f"Stimuli actual flicker frequency: {flicker_freq:.3f} Hz"
        #     f"\n{config_args.extra_plot_info}")

        # plt.tight_layout()

        # plt.savefig(
        #     output_dir /
        #     f'flicker_freq_{flicker_freq:.3f}_power_shift_marginalized.png')
        
        # plt.close(fig_marginals)

        # endregion - plots speed selection type ########################################

        # region - reduced plot similar to Peirce 2013 ##################################

        # Ready for publication
        plt.rcParams.update({
            'font.family': 'serif',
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

        # Reduced plot similar to Peirce 2013
        # UNIFORM PLOT SETTINGS: Fixed dimensions to ensure consistency across all plots
        # Main plot area width, height in inches
        PLOT_WIDTH = 10.0
        PLOT_HEIGHT = 10.0
        # Legend width in inches (reserved space on the right)
        LEGEND_WIDTH = PLOT_WIDTH / 2.0
        # Total figure width
        TOTAL_WIDTH = PLOT_WIDTH + LEGEND_WIDTH
        
        reduced_fig, reduced_ax = plt.subplots(1, 1, figsize=(TOTAL_WIDTH, PLOT_HEIGHT))

        # Choose the speeds closest to the chosen speeds
        chosen_speeds = config_args.reduced_plot_chosen_speeds
        available_speeds = experiment_summary['rotate_speed_limit'].unique()
        chosen_speeds = [available_speeds[np.argmin(np.abs(available_speeds - speed))]
                         for speed in chosen_speeds]
        
        reduced_group = group[group['rotate_speed_limit'].isin(chosen_speeds)]

        part_1_data = reduced_group[reduced_group['speed_selection_type'] == 'OPP.']
        part_1_data = part_1_data.sort_values('rotate_speed_limit')
        part_2_data = reduced_group[reduced_group['speed_selection_type'] == 'MIXED']
        part_2_data = part_2_data[part_2_data['rotate_speed_limit'] == chosen_speeds[-1]]

        reduced_ax.plot(np.arange(len(chosen_speeds)),
                           part_1_data['power_shift_at_power_shift_peak_final'],
                           label='Opposite', color='blue', marker='o', markersize=12,
                           markeredgewidth=2, markeredgecolor='white')
        reduced_ax.scatter(len(chosen_speeds),
                           part_2_data['power_shift_at_power_shift_peak_final'],
                           label='Mixed', color='red', s=200, marker='o',
                           edgecolors='white', linewidths=2, zorder=5)
        reduced_ax.set_xticks(np.arange(len(chosen_speeds) + 1))
        reduced_ax.set_xticklabels(
            [f"{speed:.0f}" for speed in chosen_speeds] + ['Mixed speeds'])
        reduced_ax.set_xlabel('Rotation speed limits (deg/s)')
        reduced_ax.set_ylabel('Peak power shift')
        reduced_ax.set_ylim(0.5, 25)
        reduced_ax.set_yscale('log')
        reduced_ax.invert_yaxis() # flip to make it similar to Peirce 2013
        
        # Add horizontal line at y=1
        reduced_ax.axhline(y=1, color='black', linestyle='--', linewidth=2, alpha=0.7)
        
        # Place legend outside the plot area on the right with fixed width
        reduced_ax.legend(loc='center left', 
                         bbox_to_anchor=(1.02, 0.5),
                         frameon=True, 
                         fancybox=True)
        
        # Adjust subplot to ensure legend fits within the allocated space
        plt.subplots_adjust(right=PLOT_WIDTH/TOTAL_WIDTH)
        
        # Add arrow to indicate stronger silencing
        # Position arrow on the left side of the y-axis (flipped direction)
        reduced_ax.annotate('', xy=(-0.18, 0.2), xytext=(-0.18, 0.8),
                           xycoords='axes fraction', textcoords='axes fraction',
                           arrowprops=dict(arrowstyle='->', lw=3, color='black'))
        reduced_ax.text(-0.2, 0.5, 'Stronger silencing', 
                       rotation=90, va='center', ha='center',
                       transform=reduced_ax.transAxes, fontsize=24)

        # reduced_fig.suptitle(
        #     f"Peak power shift for incoherent motion. "
        #     f"Stimuli actual flicker frequency: {flicker_freq:.3f} Hz"
        #     f"\n{config_args.extra_plot_info}")
        
        # Don't use tight_layout as we've manually adjusted the subplot
        # plt.tight_layout()

        plt.savefig(
            output_dir /
            f'peirce2013-flicker_freq_{flicker_freq:.3f}_reduced_plot.pdf')
        
        plt.close(reduced_fig)

        # endregion - reduced plot similar to Peirce 2013 ###############################


if __name__ == '__main__':
    logging.basicConfig(
            level=logging.INFO,
            format='[%(levelname)s] %(message)s')
    
    config_args = tyro.cli(PlotMultiplePeirce2013ExperimentData)
    main(config_args)
