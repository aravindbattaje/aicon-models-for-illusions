# Author: Aravind Battaje

# region big imports ##########################################################

# Config data structure
from configs import ExperimentConfig

# Logging
import logging

# To get the current time
from datetime import datetime

# Regex for parsing the input stimuli directory
import re

# To read (and possibly write) objdata files
import json

# To process objdata files 
import pandas as pd

# To dump arguments (and possibly other things) to a 
# file in the experiment directory
import pickle

# The essentials for computation
import numpy as np
import cv2

# For progress bar
from tqdm import tqdm

# endregion big imports #######################################################

class LuminanceSilencingByMotionModel:
    def __init__(self, config_args: ExperimentConfig):
        """Luminance silencing by motion model."""

        # NOTE: config_args can be obtained either directly
        # through the ExperimentConfig dataclass or by
        # obtain using tyro to parse the command line arguments
        # which are then packed into the ExperimentConfig dataclass
        self.config_args = config_args

        # Setup model
        # Using this form instead of doing all in init because
        # it is closer to the first implementation in "main.py"
        # and it could allow to be independently managed in the future
        self.setup()

        # Preprocess signals
        # Again, same reason as above to factorize this into a separate method
        self.preprocess_signals()

        # Create instances of the filters used in the model
        from object_motion_filter import ObjectMotionFilter
        self.object_motion_filter = ObjectMotionFilter(
            config_args=self.config_args,
            num_objects=self.num_objects_per_input)

        # NOTE typically, initialization is not required. But on experimentation
        # it was found that the initial interaction between downstream filters
        # due to this not being set creates unnecessary delays,
        # requiring longer input sequences to reach steady state.
        self.object_motion_filter.init_states(
            self.objdata_list_with_partial_l_partial_t[0])

        from object_luminance_filter import ObjectLuminanceFilter
        self.object_luminance_filter = ObjectLuminanceFilter(
            config_args=self.config_args,
            num_objects=self.num_objects_per_input)

    def setup(self):
        """Setup everything the model requires to run,
        including raw inputs, output paths, and logging."""

        # Fetch the current time into a string
        self.execution_start_time = datetime.now().isoformat()

        # Create experiment directory, if it doesn't exist
        self.config_args.experiment_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        if self.config_args.logging_config.log_to_file:
            logging.basicConfig(
                level=self.config_args.logging_config.log_level.value,
                format=self.config_args.logging_config.log_format,
                filename=self.config_args.experiment_dir / 'experiment_log.log',
                filemode='w')
        else:
            logging.basicConfig(
                level=self.config_args.logging_config.log_level.value,
                format=self.config_args.logging_config.log_format)
        logging.info(f'Execution start time: {self.execution_start_time}')

        # Take note of the current device
        logging.info(f'Preferred device for PyTorch: {self.config_args.device}')

        # Dump argument to files in the experiment directory
        # First the binary form
        with open(self.config_args.experiment_dir / "experiment_config_args.pkl", "wb") as f:
            pickle.dump(self.config_args, f)
        # But also a human-readable version
        with open(self.config_args.experiment_dir / "experiment_config_args.txt", "w") as f:
            f.write(repr(self.config_args))

        # Load paths to the input stimuli and sort if required 
        input_stimuli_img_paths = self.config_args.io_config.input_stimuli_dir.glob(
            self.config_args.io_config.input_img_glob)
        input_objdata_paths = self.config_args.io_config.input_stimuli_dir.glob(
            self.config_args.io_config.input_objdata_glob)
        if self.config_args.io_config.order_input_by_number:
            # e.g. 'input_stimuli/luminanceVariation5/luminanceVariation518.png' -> 518
            input_stimuli_paths = sorted(
                input_stimuli_img_paths, key=lambda x: int(re.split(r"(\d+)", x.stem)[-2]))
            input_objdata_paths = sorted(
                input_objdata_paths, key=lambda x: int(re.split(r"(\d+)", x.stem)[-2]))
        logging.info(f'Found {len(input_stimuli_paths)} input stimuli images'
                    f' and {len(input_objdata_paths)} objdata files.')
        logging.debug(f'Input stimuli images paths: {input_stimuli_paths}')
        logging.debug(f'Input objdata paths: {input_objdata_paths}')

        # region setup/load stimuli and objdata

        # NOTE BLOCK START -- RAW AND PROCESSED IMAGES HANDLING
        # Below large parts of the image processing is 
        # commented out or put under if blocks!!!
        # That's because the model does not take raw images as input
        # or processed images as input anymore! Instead it solely takes the
        # object data as input. Still it'll be useful to retain this code for
        # when raw input images are also required!! So they are either
        # commented out or placed under some clauses that can be easily removed.

        logging.info(f'NOTE: currently not processing the images! Only objdata!')
        # Still the following assert should happen because visualization might use it!
        assert len(input_stimuli_paths) == len(input_objdata_paths)

        # img_list = []
        self.objdata_list = []

        for ix, (image_path, objdata_path) in tqdm(enumerate(
            zip(input_stimuli_paths, input_objdata_paths)),
            desc="Loading input",
            disable=not self.config_args.progress_bar,
            total=len(input_stimuli_paths)):
            try:
                # Just load the first one to get the size
                # When image needs to be processed downstream for 
                # input (ref COMMENT BLOCK above), 
                # then simply remove this check
                if ix == 0:
                    # Read image as grayscale
                    img_ix = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                    orig_img_ix_size = img_ix.shape

                # Read objdata
                with open(objdata_path, "r") as f:
                    objdata_raw_ix = json.load(f)

                    objdata_ix = pd.DataFrame(objdata_raw_ix)

                    # Set index to the dot index
                    # NOTE: this "ix" is different to the ix of this loop!
                    objdata_ix = objdata_ix.set_index("ix")

                    # Make sure "loc" is an array, and not a list
                    objdata_ix["loc"] = objdata_ix["loc"].apply(
                        lambda x: np.array(x))

                # Just load the first one to get the size
                # When image needs to be processed downstream for 
                # input (ref COMMENT BLOCK above), 
                # then simply remove this check
                if ix == 0:
                    # Resize image and adjust objdata content if required
                    if self.config_args.io_config.resize_input_imgs:
                        img_ix = cv2.resize(
                            img_ix, self.config_args.io_config.resize_input_img_size)
                        final_img_ix_size = img_ix.shape
                    else:
                        final_img_ix_size = orig_img_ix_size

                # Adjust objdata content to normalized image size
                objdata_ix["loc"] = objdata_ix["loc"].apply(
                    lambda x: x / np.array(orig_img_ix_size))
                objdata_ix["size"] = objdata_ix["size"] * (
                    1 / orig_img_ix_size[0]) # assuming square images and circular objects
                    
                # Make luminance values [-1, 1] instead of [0, 1]
                objdata_ix["lum"] = objdata_ix["lum"] * 2.0 - 1.0

                # Add to lists
                # img_list.append(img_ix)
                self.objdata_list.append(objdata_ix)

            except Exception as e:
                logging.error(f"At {ix}, failed to load {image_path}/{objdata_path}.")
                logging.error(e)
                continue

        logging.info(f"Loaded images/objdata.")

        # Keep final image size for later
        # final_input_img_size = img_list[-1].shape # same as final_img_ix_size
        self.final_input_img_size = final_img_ix_size

        # # Load images into tensor and normalize. But first, convert to numpy array.
        # # Why? Because it's faster to load a numpy array into a torch tensor!
        # input_img_stack = np.stack(img_list, axis=0, dtype=np.float32)
        # input_img_stack = (torch.from_numpy(
        #     input_img_stack).to(config_args.device) / 255.0) * 2.0 - 1.0 # [-1, 1]
        # logging.debug(f"{input_img_stack.shape = }")

        # NOTE BLOCK END -- RAW AND PROCESSED IMAGES HANDLING

        self.input_data_length = len(self.objdata_list)

        # endregion setup/load stimuli and objdata

    def preprocess_signals(self):
        """Preprocess the signals for the model."""

        # NOTE BLOCK START -- RAW AND PROCESSED IMAGES HANDLING
        # Below is commented out because the model does not take raw images as input
        # or processed images as input anymore! Instead it solely takes the
        # object data as input. Still it'll be useful to retain this code for
        # when raw input images are also required!!

        # # Perform temporal low-pass filter of the space-time volume
        # # This would "smear" the power in space and time

        # # Prepare the kernel for 3D convolution
        # LEN_SMOOTHING_KERNEL = 5
        # temporal_smoothing_kernel = (torch.ones(
        #     LEN_SMOOTHING_KERNEL) / LEN_SMOOTHING_KERNEL).to(config_args.device)
        # temporal_smoothing_kernel = temporal_smoothing_kernel.reshape(1, 1, -1, 1, 1)

        # # Prepare the input image stack for convolution
        # # n, h, w -> 1, c, t, h, w (where c = 1, t = n)
        # input_img_stack_for_smoothing = input_img_stack.unsqueeze(0).unsqueeze(0)

        # # Do the convolution
        # input_img_stack_smoothed = torch.nn.functional.conv3d(
        #     input_img_stack_for_smoothing,
        #     temporal_smoothing_kernel,
        #     padding='same') # maintain the same size
        # input_img_stack_smoothed = input_img_stack_smoothed.squeeze()

        # NOTE BLOCK END -- RAW AND PROCESSED IMAGES HANDLING

        # NOTE currently it makes sense to have this fixed FPS
        # But if stimuli generation changes, then adjust this with config
        self.STIMULI_FPS = 60

        # Calculate "ground-truth" partial_l / partial_t

        self.objdata_list_with_partial_l_partial_t = []
        for step_ix in range(1, self.input_data_length):
            # NOTE: Considering an object as a point mass, even though
            # it has a size. This is a simplifying assumption.
            # With this assumption (and 0 being the center of luminance),
            # partial_l / partial_t becomes a simple function of the
            # the total observed change, del_l, the change in dependent
            # variable X, dX / dt, and partial_l / partial_X. 
            # partial_l / partial_X is approximated by the actual value
            # of luminance at the current time step, l.
            # This would be the gradient from the positive direction. Due to this
            # dX / dt will also only affect from the positive direction!

            # NOTE: not asserting that the number of objects is constant!
            # That's the responsibility of the objdata generation script!
            objdata_at_t_minus_1 = self.objdata_list[step_ix - 1]
            objdata_at_t = self.objdata_list[step_ix]

            # Get the direct quantities
            del_l = (objdata_at_t["lum"] - objdata_at_t_minus_1["lum"]) * self.STIMULI_FPS
            dXdt = (objdata_at_t["loc"] - objdata_at_t_minus_1["loc"]) * self.STIMULI_FPS
            dXdt_np = np.stack(dXdt.values) # to split into x and y components
            dxdt = dXdt_np[:, 0]
            dydt = dXdt_np[:, 1]
            partial_l_partial_x = objdata_at_t["lum"] # radially symmetric
            partial_l_partial_y = objdata_at_t["lum"] # radially symmetric
            
            # Calculate partial_l / partial_t
            # partial_l_partial_t = del_l - dl / dX * dX / dt
            partial_l_partial_t = (
                del_l - partial_l_partial_x * dxdt - partial_l_partial_y * dydt)
            
            self.objdata_list_with_partial_l_partial_t.append(
                objdata_at_t.assign(partial_l_partial_t=partial_l_partial_t))
            if self.config_args.use_gt_dxdt:
                self.objdata_list_with_partial_l_partial_t[-1]["dXdt"] = dXdt
            
        self.objdata_list_with_partial_l_partial_t.insert(
            0, self.objdata_list[0].assign(
                partial_l_partial_t=np.zeros_like(self.objdata_list[0]["lum"])))
        if self.config_args.use_gt_dxdt:
            self.objdata_list_with_partial_l_partial_t[0]["dXdt"] = dXdt*0.0
        
        assert len(self.objdata_list_with_partial_l_partial_t) == self.input_data_length

        ######################################################################
        # NOTE the REST of the code assumes number of objects 
        # in objdata is constant across time!
        # This simplifying assumption lets us employ vectorization downstream.
        # This should be fine for the foreseeable future!
        for step_ix in range(len(self.objdata_list_with_partial_l_partial_t)):
            assert (len(self.objdata_list_with_partial_l_partial_t[step_ix]) 
                    == len(self.objdata_list_with_partial_l_partial_t[0]))
        self.num_objects_per_input = len(self.objdata_list_with_partial_l_partial_t[0])
        ######################################################################

    def step(self, step_ix: int):
        """Run a step of the model.
        
        NOTE: step_ix is an index that stands for MANY things!
        It means that the model reads step_ix-th preloaded input data,
        processes step_ix-th step of each filter in the model,
        writes step_ix-th output data to the output directory, etc.
        The typical use case is for a main loop to iterate over this
        method for each step_ix from 0 to the length of the input data.
        If the calling function (or main loop) calls it in a different 
        order, the model will NOT work as expected!!!
        """

        # Get the object data for the current time step
        objdata_ix = self.objdata_list_with_partial_l_partial_t[step_ix]

        # NOTE BLOCK START -- RAW AND PROCESSED IMAGES HANDLING
        # Below is commented out because the model does not take raw images as input
        # or processed images as input anymore! Instead it solely takes the
        # object data as input. Still it'll be useful to retain this code for
        # when raw input images are also required!!

        # img_input_ix = input_img_stack_smoothed[step_ix]

        # # Visualize the effective input (for now, temporally smoothed)
        # if (config_args.visu_config.plot and
        #     config_args.visu_config.plot_level.value >=
        #     config_args.visu_config.PlotLevel.ALL.value):

        #     # Prepare file name
        #     img_eff_input_stem_name = (
        #         config_args.visu_config.files_config.img_eff_input.replace(
        #             "*", f"{step_ix:04d}"))
            
        #     # Normalize image and convert to numpy
        #     img_eff_input_ix = (img_input_ix + 1.0) / 2.0 * 255.0
        #     img_eff_input_ix = img_eff_input_ix.cpu().numpy().astype(np.uint8)

        #     # Write image
        #     cv2.imwrite(
        #         str(config_args.experiment_dir / img_eff_input_stem_name),
        #         img_eff_input_ix)
            
        # NOTE BLOCK END -- RAW AND PROCESSED IMAGES HANDLING

        # Unleash the filters!
        self.object_motion_filter.predict(dt=1/self.STIMULI_FPS)
        self.object_motion_filter.update_from_objdata(
            objdata_ix,
            ix=step_ix)
        self.object_motion_filter.update_from_luminance_and_fast_path(
            self.object_luminance_filter.get_object_state_mean(),
            self.object_luminance_filter.get_object_state_cov(),
            objdata_ix,
            ix=step_ix
        )
        self.object_motion_filter.update_from_neighbors(ix=step_ix)

        self.object_luminance_filter.predict(dt=1/self.STIMULI_FPS)
        self.object_luminance_filter.update_from_slow_path(
            self.object_motion_filter.get_object_motion_mean(),
            self.object_motion_filter.get_object_motion_cov(),
            objdata_ix,
            ix=step_ix)
        if self.config_args.lum_from_motion_enabled:
            self.object_luminance_filter.update_from_fast_path(
                self.object_motion_filter.get_object_motion_mean(),
                self.object_motion_filter.get_object_motion_cov(),
                objdata_ix,
                ix=step_ix)

        # Dump filter states
        self.object_luminance_filter.dump_states(
            objdata_ix,
            step_ix)
        
        # Visualize filter statuses
        self.object_motion_filter.visualize(
            objdata_ix, 
            self.final_input_img_size,
            step_ix)
        self.object_luminance_filter.visualize(
            objdata_ix, 
            self.final_input_img_size,
            step_ix)

    def tear_down(self):
        """Tear down the model."""
        # NOTE: not doing anything for now. But could be useful in the future
        # to close file handles, etc.
        pass