# Author: Aravind Battaje

import sys

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Tuple, Set
from pathlib import Path
import re

from matplotlib import pyplot as plt
from matplotlib.widgets import Slider, RadioButtons

from PIL import Image

import logging

import tyro
import pickle

from configs import ExperimentConfig


@dataclass(frozen=True)
class ArgsConfig:
    """Interactive visualizer for the results stored in an experiment directory"""

    experiment_dir: tyro.conf.Positional[Path]
    """Path to the experiment directory. 
    The directory must contain the experiment configuration in binary 
    (experiment_config_args.pkl) and images as result files"""

    name: Optional[str] = None
    """Name of the visualized (interactive) animation. 
    If not provided, the name will be extracted from the experiment directory"""

    make_animation: bool = False
    """If True, instead of showing an interactive animation, 
    the animation will be saved as mp4 files in the animation output directory"""

    animation_output_dir: Optional[Path] = None
    """If provided, the animation will be saved in that directory.
    Else, it will be stored in the experiment directory"""

    temporal_kernel_size: int = 0
    """Temporal kernel size used in experiments. 
    It can either be 0 or an odd number."""

    def __post_init__(self):
        assert self.temporal_kernel_size % 2 == 1 or self.temporal_kernel_size == 0, \
            f'Temporal kernel size must be odd. Got {self.temporal_kernel_size}'
   

def main():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(message)s')
    visualizer_args = tyro.cli(ArgsConfig)

    with open(visualizer_args.experiment_dir / 'experiment_config_args.pkl', 'rb') as f:
        experiment_args : ExperimentConfig = pickle.load(f)

    # Get all stimuli files
    stimuli_files = list(
        experiment_args.io_config.input_stimuli_dir.glob(experiment_args.io_config.input_img_glob))
    stimuli_files.sort(key=lambda x: int(re.split(r"(\d+)", x.stem)[-2]))
    logging.info(f'Number of stimuli files: {len(stimuli_files)}')

    # Get all types of experiment result files
    # Iterate over the fields and glob all the files
    # Alternatively, following can done to iterate over fields
    # But, the current implementation is way more readable
    # for field in fields(files_config):
    results_files = {}
    for key_name, pattern in asdict(experiment_args.visu_config.files_config).items():
        this_results_files = list(visualizer_args.experiment_dir.glob(pattern))

        if len(this_results_files) == 0:
            logging.warning(
                f'No results files found for {key_name} with pattern {pattern}. Skipping...')
            continue

        # Sort them according to the last integer in the filename
        this_results_files.sort(key=lambda x: int(re.split(r"(\d+)", x.stem)[-2]))

        results_files[key_name] = this_results_files
        logging.info(f'Number of results files for {key_name}: {len(this_results_files)}')

    # Trim all lists to fit to the temporal kernel window size restriction
    if visualizer_args.temporal_kernel_size != 0:
        original_stimuli_files_len = len(stimuli_files)
        with_temporal_window_stimuli_files_len = (
            original_stimuli_files_len - visualizer_args.temporal_kernel_size + 1)
        stimuli_files = stimuli_files[
            visualizer_args.temporal_kernel_size//2:-(visualizer_args.temporal_kernel_size//2)]
        assert len(stimuli_files) == with_temporal_window_stimuli_files_len
    
        for key_name in results_files:
            # If the number of result files is as original stimuli files,
            # that's OK, go ahead and trim
            if len(results_files[key_name]) == original_stimuli_files_len:
                results_files[key_name] = results_files[key_name][
                    visualizer_args.temporal_kernel_size//2:-(visualizer_args.temporal_kernel_size//2)]
                
            # If the number of result files is as with temporal window stimuli files,
            # that's OK, and no need to trim
            elif len(results_files[key_name]) == with_temporal_window_stimuli_files_len:
                pass

            # Else, something is wrong, warn and skip        
            else:
                logging.error(
                    f'Number of result files for {key_name} is not as expected! Skipping...')
                results_files.pop(key_name)

    # Stop if no results files are found
    if len(results_files) == 0:
        logging.error('No results files found! Exiting...')
        sys.exit(-1)

    ##### START (interactive) plotting #####
    # What is an (interactive) plot?
    #   - a series of stimulus-result pair that can be scrubbed through
    #   - a radio button that switches between different types of results
    # If animation is requested, same thing, at a fixed frame rate
    # Each type of result (radio button) is a different animation file

    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    fig.subplots_adjust(left=0.25, bottom=0.15)

    # Add name of the experiment to the window title
    if visualizer_args.name is None:
        experiment_name = experiment_args.name
    else:
        experiment_name = visualizer_args.name
    fig_manager = plt.get_current_fig_manager()
    fig_manager.set_window_title(
        f'Interactive visualizer: {experiment_name}')
    
    # Plot first image-result pair
    first_stimuli_img = Image.open(stimuli_files[0])
    first_result_key = list(results_files.keys())[0]
    first_result_img = Image.open(results_files[first_result_key][0])
    stimuli_img_plot = ax[0].imshow(first_stimuli_img, cmap='gray')
    result_img_plot = ax[1].imshow(
        first_result_img, cmap='gray' if first_result_img.mode == 'L' else None)
    ax[0].set_title('Stimulus #0')
    ax[1].set_title(f'{first_result_key} #0')
    ax[0].axis('off')
    ax[1].axis('off')

    # Add slider
    slider_ax = fig.add_axes([0.25, 0.05, 0.65, 0.03])
    slider = Slider(
        slider_ax, 'Image seq. num.', 
        0, len(stimuli_files)-1, valinit=0, valstep=1)
    
    # Add radio buttons
    radio_ax = fig.add_axes([0.025, 0.4, 0.15, 0.25])
    radio_buttons = RadioButtons(
        radio_ax, tuple(results_files.keys()), active=0)
    
    # Update the plot when slider on radio button is changed
    def update(val):
        # Get the current slider value
        slider_val = int(slider.val)

        # Update the stimulus image
        stimuli_img = Image.open(stimuli_files[slider_val])
        stimuli_img_plot.set_data(stimuli_img)
        ax[0].set_title(f'Stimulus #{slider_val}')

        # Update the result image
        result_key = radio_buttons.value_selected
        result_idx = slider_val
        result_img = Image.open(results_files[result_key][result_idx])
        if result_img.mode == 'L':
            result_img_plot.set_data(result_img)
            result_img_plot.set_cmap('gray')
        elif result_img.mode == 'RGB':
            result_img_plot.set_data(result_img)
            # result_img_plot.set_cmap(None)
        else:
            logging.error(
                f'Unknown image mode {result_img.mode} for a result {results_files[result_key][result_idx]}!')
            
        # For some reason, matplotlib 3.7.2 does not reset the color limits
        # So do it manually!
        result_img_plot.set_clim(vmin=0, vmax=255)
        ax[1].set_title(f'{result_key} #{result_idx}')

        # Redraw the plot
        fig.canvas.draw_idle()

    # Register the update function with the slider and radio buttons
    slider.on_changed(update)
    radio_buttons.on_clicked(update)

    # If animation is requested, save the animation
    if visualizer_args.make_animation:
        # First check and create the output directory
        if visualizer_args.animation_output_dir is None:
            animation_output_dir = visualizer_args.experiment_dir
        else:
            animation_output_dir = visualizer_args.animation_output_dir / experiment_name
        animation_output_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f'Saving animation to {animation_output_dir}...')
        
        import matplotlib.animation as animation
        from tqdm import tqdm

        # Define a function to update the plot for each frame of animation
        def update_plot_anim(frame):
            slider.set_val(frame)

            # update() should update the plots
            # However, FuncAnimation requires artists to be returned
            return stimuli_img_plot, result_img_plot
        
        # Create the animation for each type of result (radio button)
        animation_files_list = []
        for it, value in tqdm(
            enumerate(results_files.keys()), total=len(results_files.keys())):

            # Set super-title and change radio button
            fig.suptitle(f'Animation: {experiment_name} - {value.lower()}')
            radio_buttons.set_active(it)

            # Create the animation
            anim = animation.FuncAnimation(
                fig, update_plot_anim, 
                frames=len(stimuli_files), interval=100, blit=True)
            
            # Create a custom writer
            Writer = animation.writers['ffmpeg']
            writer = Writer(
                fps=10,
                metadata=dict(artist='Aravind Battaje'), bitrate=36000)
            
            # Save the animation
            animation_file = animation_output_dir / f'{value.lower()}.mp4'
            anim.save(animation_file, writer=writer)

            # Add to the list of animation files
            animation_files_list.append(animation_file)

        # Print the list of animation files
        logging.info(f'Animation files generated:')
        for fil in animation_files_list:
            logging.info(f'  {fil}')
    
    else:
        #  fig.suptitle('Interactive visualizer')
         plt.show()


    ##### END (interactive) plotting #####


if __name__ == '__main__':
    main()