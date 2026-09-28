import configparser
import argparse
import pathlib
import cv2
import numpy as np
import matplotlib.pyplot as plt

from color_filter import ImageColorKF
from shape_filter import StarShapeKF

import json
from datetime import datetime
cant_save_metadata = False
try:
    from git import Repo
except ImportError:
    print('WARNING! git-python not installed. So metadata will not be saved in the results directory!')
    cant_save_metadata = True


def parse_args():
    arg_parser = argparse.ArgumentParser(description='Fillin aftereffect simulator')
    arg_parser.add_argument(
        '-c', '--cfg',
        required=True,
        help='configuration file (/path/to/cfg.ini)'
    )
    arg_parser.add_argument(
        '-n', '--no-plot',
        action='store_true',
        help='turn off plotting'
    )
    arg_parser.add_argument(
        '-p', '--pretty-plot',
        action='store_true',
        help='turn on pretty plotting (ineffective if -n/--no-plot specified)'
    )
    arg_parser.add_argument(
        '-x', '--no-save-metadata',
        action='store_true',
        help='turn off storing metadata in results'
    )

    args = arg_parser.parse_args()
    return args

cmdline_args = parse_args()
config = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
config.read(cmdline_args.cfg)

# TODO: Error checking for config file
# if config.section() doesn't have ..., and min. parameters don't exist...

paths = config['Paths']
image_file_paths = config['ImageFiles']
exec_params = config['ExecParameters']

# Load images
images = {}
for it in image_file_paths:
    img = cv2.imread(image_file_paths[it])
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    images[it] = [img, img_hsv]

run_path = pathlib.Path(exec_params.get('run_name',
    fallback=pathlib.PurePath(paths['run_dir'], 'default')))
run_path.mkdir(parents=True, exist_ok=True)

# RUN Sequence
# Assume time dt = 100 ms
run_seq_raw = exec_params['run_sequence'].replace(' ', '').split(',')
print('Run sequence: ', run_seq_raw)
assert len(run_seq_raw) % 2 == 0, 'Run sequence incomplete'
run_seq = []
for it in range(0, len(run_seq_raw), 2):
    # Example:
    # [initial_stimulus, initial_stimulus_hsv, 5]
    step = [images[run_seq_raw[it]][0], images[run_seq_raw[it]][1], int(run_seq_raw[it+1])]
    run_seq.append(step)

# Optional model parameters, section [ModelParameters] of the run config.
# Both default to the published values, so a config without the section
# reproduces the published results exactly.
#   shape_process_noise: process noise of each shape estimator (default 2.5)
#   color_process_noise_gain: multiplies all color process noise, i.e. the
#       noise used without shape feedback (5.0, which also sets the initial
#       color covariance) and the shape-derived noise after clipping (default 1)
MODEL_PARAMETER_DEFAULTS = {'shape_process_noise': 2.5, 'color_process_noise_gain': 1.0}
model_params = config['ModelParameters'] if config.has_section('ModelParameters') else {}
unknown_model_params = set(model_params) - set(MODEL_PARAMETER_DEFAULTS)
assert not unknown_model_params, f'Unknown [ModelParameters] keys: {sorted(unknown_model_params)}'
SHAPE_PROCESS_NOISE = float(model_params.get('shape_process_noise', MODEL_PARAMETER_DEFAULTS['shape_process_noise']))
COLOR_PROCESS_NOISE_GAIN = float(model_params.get('color_process_noise_gain', MODEL_PARAMETER_DEFAULTS['color_process_noise_gain']))

# Initialize the two main filters
img_size = run_seq[0][0].shape[:2]
color_module = ImageColorKF(img_size, meas_noise_scale=0.33,
                            default_motion_noise_scale=5.0 * COLOR_PROCESS_NOISE_GAIN)
shape_module = StarShapeKF(default_motion_noise=SHAPE_PROCESS_NOISE)

SUPPORTED_EXECUTION_STRATEGIES = [
    'default',
    'nointeraction',
    'shape_to_color_interaction',
    'color_to_shape_interaction'
]
execution_strategy = exec_params.get('strategy', fallback='default').lower()
if execution_strategy not in SUPPORTED_EXECUTION_STRATEGIES:
    print(f'WARN: {execution_strategy} is NOT supported! Default will be used instead')

last_color_module_img, last_color_module_covs = None, None
last_shape_module_cov_mask = None

# -1 = NA
# 0 = no aftereffect
# 1 = aftereffect
after_effect_result = []

after_effect_cov = []

# The main loop: Expose color and shape filters
# to the images specified in the run sequence, in order
frame_counter = 0
for img, img_hsv, times in run_seq:
    for time in range(times):
        # Value channel, equivalent to brightness
        # channel. Can be considered to be "faster"
        # than color pathway
        img_val = img_hsv[:, :, 2]

        # Give shape filter its "measurements"
        if last_color_module_img is None or last_color_module_covs is None:
            last_meas_from_color = None
        else:
            last_meas_from_color = [last_color_module_img, last_color_module_covs]
        
        SHAPE_DELETE_COV_THRESH = 3
        shape_module.process(img_val, last_meas_from_color,
                        shape_delete_threshold=SHAPE_DELETE_COV_THRESH)
        
        # Process output of shape filter to work with
        # the image at input resolution. Since shape filter
        # only matches a template that is the size of the 
        # shape, the masks need to be extended to match
        # the resolution of input image of full resolution
        shape_names, shape_props = shape_module.get_tracked_shapes()
        # print(shape_names, shape_props)
        
        shape_masks = []
        if len(shape_props) > 0:
            shape_props_alt = list(zip(*shape_props))
            shape_centers = shape_props_alt[0]
            # shape_confs = shape_props_alt[1]
            shape_masks = shape_module.get_masks_for_shapes(shape_names, shape_centers, img_size)

        # Arrange masks from all tracked shapes
        # into a single "final mask"
        filtered_shape_masks = []

        SHAPE_COV_MULTIPLIER = 2
        shape_module_cov_mask = np.zeros(img_size) + SHAPE_DELETE_COV_THRESH * SHAPE_COV_MULTIPLIER
        for ix, shape_prop in enumerate(shape_props):
            SHAPE_CONF_THRESH = 0.75
            if shape_prop[1] < SHAPE_CONF_THRESH:
                filtered_shape_masks.append(shape_masks[ix])
            
            # This is separate compute for last feedback. 
            # Not directly related to final mask.
            #  TODO complete this comment
            inside_shape_ix = ((shape_masks[ix] == 255) & (
                shape_module_cov_mask > shape_prop[1] * SHAPE_COV_MULTIPLIER))
            shape_module_cov_mask[inside_shape_ix] = shape_prop[1] * SHAPE_COV_MULTIPLIER
        shape_module_cov_mask = np.clip(shape_module_cov_mask, 1e-1, SHAPE_DELETE_COV_THRESH)
        if COLOR_PROCESS_NOISE_GAIN != 1.0:
            shape_module_cov_mask = shape_module_cov_mask * COLOR_PROCESS_NOISE_GAIN

        if len(filtered_shape_masks) >= 1:
            final_shape_mask = filtered_shape_masks[0]
            for mask in filtered_shape_masks:
                final_shape_mask = cv2.bitwise_or(final_shape_mask, mask)
        else:
            final_shape_mask = np.zeros_like(img_val, dtype=np.uint8)
        combined_final_shape_mask_npmask = np.ma.masked_values(final_shape_mask, 0).mask

        # NOTE: Currently, setting Gaussian blur kernel size (and indirectly its Sigma)
        # as a function of the image size. Maybe a more intelligent approach has to
        # be followed instead. Also, taking the inverse of the mask, since 
        # the weight computation where this blurred mask will be used has to prioritize
        # pixels near edges rather center
        blurred_final_shape_mask = cv2.GaussianBlur(
            cv2.bitwise_not(final_shape_mask), (img_size[0] // 8 + 1, img_size[1] // 8 + 1), 0)

        # plt.imshow(blurred_final_shape_mask)
        # plt.show()
        # import sys; sys.exit(0)

        # Give color filter its "measurement"
        color_module.process(img_hsv, meas_shape_feedback=last_shape_module_cov_mask)
        
        # Get output of color filter
        color_module_img = color_module.get_current_state_as_img()
        color_module_covs = color_module.get_current_state_covs()

        current_image_aftereffect_result = -1

        # PERCEPT
        # Following a "Simple strategy" 
        color_covs_within_shape = np.ma.masked_where(combined_final_shape_mask_npmask, color_module_covs)
        color_module_img_hue_masked = np.ma.masked_where(combined_final_shape_mask_npmask, color_module_img[:, :, 0])
        color_module_img_sat_masked = np.ma.masked_where(combined_final_shape_mask_npmask, color_module_img[:, :, 1])
        COLOR_CONF_THRESH = 20
        weights_for_shape = np.ma.masked_where(combined_final_shape_mask_npmask, blurred_final_shape_mask)
        masked_cov_within_shape = np.ma.masked_invalid(color_covs_within_shape)
        weighted_avg_cov_within_shape = np.ma.average(masked_cov_within_shape, weights=weights_for_shape)
        print(f'Weighted average color covariance = {weighted_avg_cov_within_shape}')
        if weighted_avg_cov_within_shape < COLOR_CONF_THRESH:
            # We don't average color module's output if
            # uncertainty about that is low
            percept_img_hue = color_module_img_hue_masked.filled(fill_value=0)
            percept_img_sat = color_module_img_sat_masked.filled(fill_value=0)
            percept_img_val = img_val
            percept_img = np.dstack([percept_img_hue, percept_img_sat, percept_img_val])
            current_image_aftereffect_result = 0
        else:
            percept_img_hue = np.zeros_like(img_val)
            # Weighted circular mean. np or scipy doesn't have this :(
            TWO_PI = 2 * np.pi
            hue_avg_sin = np.ma.average(np.ma.sin(color_module_img_hue_masked / 255 * TWO_PI), weights=weights_for_shape)
            hue_avg_cos = np.ma.average(np.ma.cos(color_module_img_hue_masked / 255 * TWO_PI), weights=weights_for_shape)
            avg_hue = ((np.arctan2(hue_avg_sin, hue_avg_cos) + TWO_PI) % TWO_PI) / TWO_PI * 255
            percept_img_hue[~color_module_img_hue_masked.mask] = avg_hue 
            percept_img_sat = np.zeros_like(img_val)
            percept_img_sat[~color_module_img_sat_masked.mask] = np.ma.average(color_module_img_sat_masked, weights=weights_for_shape)
            percept_img_val = img_val
            percept_img = np.dstack([percept_img_hue, percept_img_sat, percept_img_val])

            # HACK to get weighted_avg_cov_within_shape == "--" 
            # TODO fix this later!
            if np.ma.all(masked_cov_within_shape.mask):
                current_image_aftereffect_result = 0
            elif weighted_avg_cov_within_shape > 7750: # Threshold derived from pyschophysical data
                current_image_aftereffect_result = 0
            else:
                current_image_aftereffect_result = 1

        after_effect_result.append(current_image_aftereffect_result)
        after_effect_cov.append(weighted_avg_cov_within_shape)
        np.savetxt(run_path / 'after_effect_results.txt', np.array(after_effect_result).astype(int))
        np.savetxt(run_path / 'after_effect_cov.txt', np.array(after_effect_cov))

        if execution_strategy == 'default':
            last_color_module_img, last_color_module_covs = color_module_img, color_module_covs
            last_shape_module_cov_mask = shape_module_cov_mask
        elif execution_strategy == 'shape_to_color_interaction':
            last_shape_module_cov_mask = shape_module_cov_mask
        elif execution_strategy == 'color_to_shape_interaction':
            last_color_module_img, last_color_module_covs = color_module_img, color_module_covs
        elif execution_strategy == 'nointeraction':
            # Do nothing = information not passed between filters
            pass

        ############# All plotting stuff

        print(frame_counter)

        if cant_save_metadata or cmdline_args.no_save_metadata:
            results_metadata = {}
        else:
            repo = Repo(pathlib.Path.cwd(), search_parent_directories=True)
            latest_commit = repo.head.commit
            results_metadata = {
                'repo_commit_hash': latest_commit.hexsha,
                'repo_commit_msg': latest_commit.message,
                'repo_commit_author_name': latest_commit.author.name,
                'repo_commit_author_email': latest_commit.author.email,
                'repo_commit_datetime': str(latest_commit.committed_datetime),
                'result_exec_datetime': datetime.now().isoformat()
            }
            # Write metadata to plaintext file in addition
            # to metadata in PNGs below
            # Will keep rewriting to the same file, 
            # but no big deal as this is a small file
            with open(
                run_path / 'results_metadata.json', 'w') as f:
                json.dump(results_metadata, f, ensure_ascii=False, indent=4)

        # Color module output (with direct values)
        if not cmdline_args.no_plot:
            color_module_img[:, :, 2] = img_val
            show_img = cv2.cvtColor(color_module_img, cv2.COLOR_HSV2RGB)
            plt.imshow(show_img)
            plt.title(f'Color module state -- {frame_counter}')
            out_file_name = f'color_img_{frame_counter}.png'
            out_file_path = run_path / out_file_name
            plt.savefig(out_file_path, metadata=results_metadata)
            plt.clf()

            # Color covariances
            plt.imshow(color_module_covs)
            plt.title(f'Color module covariances -- {frame_counter}')
            plt.colorbar()
            out_file_name = f'color_cov_{frame_counter}.png'
            out_file_path = run_path / out_file_name
            plt.savefig(out_file_path, metadata=results_metadata)
            plt.clf()

            # Percept image
            show_img = cv2.cvtColor(percept_img, cv2.COLOR_HSV2RGB)
            plt.imshow(show_img)
            plt.title(f'Percept -- {frame_counter}\nAvg color cov in shape = {weighted_avg_cov_within_shape:.2f}')
            out_file_name = f'percept_{frame_counter}.png'
            out_file_path = run_path / out_file_name
            plt.savefig(out_file_path, metadata=results_metadata)
            plt.clf()

            # Pretty plot for percept image
            if cmdline_args.pretty_plot:
                fig, axes = plt.subplots(1, 2, sharey=True, figsize=(20, 10))
                axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                axes[0].set_title('Input image', fontsize='x-large')
                axes[1].imshow(show_img)
                axes[1].set_title(f'Percept\nAvg color cov in shape = {weighted_avg_cov_within_shape:.2f}', fontsize='x-large')
                fig.suptitle(f'Frame {frame_counter}', fontsize='xx-large')
                out_file_name = f'pretty_{frame_counter}.png'
                out_file_path = run_path / out_file_name
                fig.savefig(out_file_path, bbox_inches='tight', metadata=results_metadata)

        frame_counter += 1
