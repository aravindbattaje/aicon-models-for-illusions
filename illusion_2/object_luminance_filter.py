# Author: Aravind Battaje

import logging

from typing import Tuple
from configs import ExperimentConfig

import numpy as np
import pandas as pd
import pickle
import cv2
import torch
from torch.func import vmap

from all_your_bayes.filters import ( ImplicitMeasurementModel, MIMEKF )

from interconnections import object_motion_lumderivs_constraint
# from interconnections import object_luminance_constancy_constraint

class ObjectLuminanceFilter:
    def __init__(self,
                 config_args: ExperimentConfig,
                 num_objects: int,
                 ):
        self.config_args = config_args
        self.num_objects = num_objects

        # Base model for object luminance filter
        class ObjectLuminanceEKF(MIMEKF):
            def __init__(self):
                """State is [lum, del_lum]
                
                NOTE: Correspondence of filter objects is done through IDs,
                and not x_pos and y_pos! Other than correspondence, it could 
                still make sense to have x_pos, y_pos in this filter 
                especially if there is any need for geometrical grouping 
                of objects. For now, this is ignored!
                """
                super().__init__(state_dim=2)

                # TODO tune motion noise
                self.set_static_motion_noise(
                    torch.diag(torch.tensor([1e-2, 1e-1])))
                
            def motion_model(self, x, u) -> torch.Tensor:
                """Constant velocity for luminance
                
                NOTE: Correspondence of filter objects is done through IDs,
                and not x_pos and y_pos! Other than correspondence, it could 
                still make sense to have x_pos, y_pos in this filter 
                especially if there is any need for geometrical grouping 
                of objects. For now, this is ignored!
                """
                dt = u[0]
                lum = x[0]
                del_lum = x[1]

                # A reasonable stand-in for saturation --> clipping
                lum_next = torch.clip(lum + del_lum * dt, -1, 1)
                
                # NOTE it might be worth introducing a (small) tendency 
                # to diminish change in luminance to zero
                # i.e., del_lum_next = del_lum * 0.95
                # But turns out it is not necessary! 
                # The interplay of other mechanisms within this
                # filter is enough to produce the desired behavior
                del_lum_next = del_lum

                return torch.stack(
                    [lum_next, del_lum_next])
            
        # Measurement from slow path
        class ObjectLuminanceFromSlowPath(ImplicitMeasurementModel):
            def __init__(self):
                """Measurement is [lum],
                State is [lum, del_lum]
                
                NOTE: Correspondence of filter objects is done through IDs,
                and not x_pos and y_pos! Other than correspondence, it could 
                still make sense to have x_pos, y_pos in this filter 
                especially if there is any need for geometrical grouping 
                of objects. For now, this is ignored!
                """
                
                # After initial experimentation, it makes sense to NOT 
                # have outlier rejection for this measurement model
                # That's because the accumulation of information is 
                # controlled directly by the magnitude of motion,
                # making the role of outlier rejection redundant
                # Enabling can confound! Because with larger noise,
                # the lower the chance of outlier rejection!
                super().__init__(state_dim=2,
                                 meas_config={'lum': 1},
                                 outlier_rejection_enabled=False,
                                 outlier_threshold=1e-1)
                
            def implicit_measurement_model(self, x, meas_dict) -> torch.Tensor:
                """Direct mapping in luminance"""
                lum = x[0]
                meas_lum = meas_dict['lum']

                return torch.atleast_1d(lum - meas_lum)
            
        # Measurement from fast path (motion and change in luminance)
        class ObjectLuminanceFromFastPath(ImplicitMeasurementModel):
            def __init__(self):
                """Measurements are 
                    1) [dxdt, dydt],
                    2) [dldt] (partial derivative)
                State is [lum, del_lum]
                
                NOTE: Correspondence of filter objects is done through IDs,
                and not x_pos and y_pos (which should be available from motion filter)!
                """
                # NOTE during early experimentation, it made sense to have
                # a small amount of outlier rejection for this measurement model
                # But after introducing the clipping in the motion model
                # this is not necessary!
                super().__init__(state_dim=2,
                                 meas_config={
                                     'object_motion': 2,
                                     'partial_l_partial_t': 1},
                                 outlier_rejection_enabled=False,
                                 outlier_threshold=1e0)
                
            def implicit_measurement_model(self, x, meas_dict) -> torch.Tensor:
                meas_dxdt = meas_dict['object_motion'][0]
                meas_dydt = meas_dict['object_motion'][1]
                meas_dXdt = torch.stack([meas_dxdt, meas_dydt])

                meas_dldt = meas_dict['partial_l_partial_t']

                # Formulation where internal luminance value is used
                # NOTE: The luminance is taken directly as the spatial gradient!
                # For this to work, the luminance should be zero-centered!
                # That is, gray is 0, white is +ve, black is -ve
                approx_dldx = x[0] # assuming radially symmetric
                approx_dldy = x[0] # assuming radially symmetric
                approx_dldX = torch.stack([approx_dldx, approx_dldy])

                # Formulation where luminance is received externally
                # In case getting external measurement for spatial gradient
                # approx_dldX = meas_dict['partial_l_partial_X']

                del_lum = x[1]

                # Option 1: Motion luminance derivative constraint
                # NOTE: if del_lum is diminished over time in the motion
                # model, this can get similar behavior as option 2
                constraint = object_motion_lumderivs_constraint(
                    meas_dXdt, approx_dldX, meas_dldt, del_lum)

                # Option 2: Brightness constancy constraint
                # constraint = object_luminance_constancy_constraint(
                #     meas_dXdt, approx_dldX, meas_dldt)

                return torch.atleast_1d(constraint)
            
        # Instances of base model and measurement models
        self._object_luminance_ekf = ObjectLuminanceEKF().to(self.config_args.device)
        self._object_luminance_from_slow_path = ObjectLuminanceFromSlowPath().to(
            self.config_args.device)
        self._object_luminance_from_fast_path = ObjectLuminanceFromFastPath().to(
            self.config_args.device)
        
        # Buffer template for the base model
        _object_luminance_ekf_base_model_buffers = dict(self._object_luminance_ekf.named_buffers())

        # Some asserts to make sure downstream won't be affected
        # if implementation of MIMEKF changes
        assert 'state_mean' in _object_luminance_ekf_base_model_buffers
        assert 'state_cov' in _object_luminance_ekf_base_model_buffers

        # Actual buffers (filter bank) for all objects of this filter
        self._object_luminance_ekf_buffers = {
            'state_mean': _object_luminance_ekf_base_model_buffers['state_mean'].repeat(
                self.num_objects, 1),
            'state_cov': _object_luminance_ekf_base_model_buffers['state_cov'].repeat(
                self.num_objects, 1, 1)
        }

        # vmapped EKF functions over the filter bank
        self._object_luminance_ekf_predict = vmap(
            self._object_luminance_ekf.functional_call_to_predict,
            in_dims=(0, None), # map buffers; nomap u
            out_dims=0)
        self._object_luminance_ekf_update = vmap(
            self._object_luminance_ekf.functional_call_to_update_with_specific_meas,
            in_dims=(0, None, 0), # map buffers; nomap measurement model; map measurements
            out_dims=0)
        
    def get_object_luminance_mean(self) -> torch.Tensor:
        """Get the mean of the object luminance filter"""
        return self._object_luminance_ekf_buffers['state_mean'][:, 0]
    
    def get_object_luminance_cov(self) -> torch.Tensor:
        """Get the covariance of the object luminance filter"""
        return self._object_luminance_ekf_buffers['state_cov'][:, 0, 0]
    
    def get_object_state_mean(self) -> torch.Tensor:
        """Get the mean of the object luminance filter"""
        return self._object_luminance_ekf_buffers['state_mean']
    
    def get_object_state_cov(self) -> torch.Tensor:
        """Get the covariance of the object luminance filter"""
        return self._object_luminance_ekf_buffers['state_cov']
    
    def predict(self,
                dt : float = 1,
                ix : int = -1) -> None:
        """Apply predict for all objects in the filter bank"""
        self._object_luminance_ekf_buffers = self._object_luminance_ekf_predict(
            self._object_luminance_ekf_buffers,
            {'u': torch.tensor([dt]).to(self.config_args.device)})
        
    def update_from_slow_path(self,
                            object_motion_means,
                            object_motion_covs,
                            objdata : pd.DataFrame, # for luminance info
                            ix : int = -1) -> None:
        """Update all objects in filter from object data"""

        # NOTE: Input should come from spatiotemporal (low-passed) volume
        # But here, we pretend we get this from the object data itself, with a 
        # an articially high degree of uncertainty that depends on motion!
        # TODO please change this to use spatiotemporal volume!!!

        # Rationale behind scaling by norm of motion:
        # Currently, the information this filter receives is simulated
        # from the object data itself. But in reality, this information
        # a low-passed spatiotemporal volume should relied upon lesser
        # with higher motion "energy." Because energy in spatiotemporal
        # volume will be smeared across space time, the extent to which
        # is totally dependent on the speed itself! So here, this is 
        # somewhat simulated by having the uncertainty in the measurement
        # scale with the norm of the motion. 
        # TODO also modulate through object_motion_covs (weights for the norm?)
        motion_based_noise_scaling_for_objects = torch.norm(
            object_motion_means, dim=1) * 1e3

        meas_dict = {
            'lum': torch.tensor(
                objdata["lum"].values, dtype=torch.float32).to(self.config_args.device)
        }
        custom_measurement_noise = {
            'lum': torch.tensor([1e-2]).repeat(
                self.num_objects, 1).to(
                    self.config_args.device) + motion_based_noise_scaling_for_objects.unsqueeze(1)
        }
        self._object_luminance_ekf_buffers = self._object_luminance_ekf_update(
            self._object_luminance_ekf_buffers,
            self._object_luminance_from_slow_path,
            {'meas_dict': meas_dict,
             'custom_measurement_noise': custom_measurement_noise})
        
    def update_from_fast_path(self,
                           object_motion_means,
                           object_motion_covs,
                           objdata : pd.DataFrame, # for luminance change info
                           ix : int = -1) -> None:
        """Update all objects in this filter (bank) from object motion 
        tracked in its own filter (bank) and fast path luminance change"""

        # NOTE: Assumption for following code is that the order of objects
        # in motion variables matches that of this filter bank, AND those in objdata!
        # So, the IDs are coded implicitly by the order of storage.
        # Make sure to change accordingly if this assumption changes!

        # In case, "ground truth" spatial gradient is provided to the model,
        # then uncomment below and and supply this as yet another measurement
        # say 'partial_l_partial_X' in meas_dict
        # Here (as in the filter itself) the luminances 
        # are taken directly as the spatial gradient!
        # And rotational symmetry is assumed, 
        # so partial_l_partial_x = partial_l_partial_y
        # dfdX_external_xy = np.stack(
        #     [objdata["lum"].values, objdata["lum"].values], axis=1)

        meas_dict = {
            'partial_l_partial_t': torch.tensor(
                objdata["partial_l_partial_t"].values, dtype=torch.float32).to(self.config_args.device)
        }
        if self.config_args.use_gt_dxdt:
            # When would you use this?! As motion filter is currently
            # being updated largely through "slow path", its dXdt will
            # start lagging and that has interesting implications for
            # faster speeds! Depending on the evaluation metric, silencing
            # might seem like going DOWN after some speed (> ~200 deg/s)
            # In such case, just to see the trend at higher speeds,
            # while still using the interesting noise dynamics that 
            # comes through (remember noise below is unaffected by this)
            # from motion filter, this can be used!
            meas_dict['object_motion'] = torch.tensor(
                np.stack(objdata["dXdt"].values), dtype=torch.float32).to(self.config_args.device)
        else:
            meas_dict['object_motion'] = object_motion_means

        custom_measurement_noise = {
            # 'object_motion': torch.diagonal(
            #     object_motion_covs, dim1=-2, dim2=-1) * 1e3, # Just to simulate a high/low confidence
            
            # NOTE even when GT dXdt is used, the noise of original
            # estimates is used below!!!
            'object_motion': object_motion_covs,
            'partial_l_partial_t': torch.tensor([1e-3]).repeat(
                self.num_objects, 1).to(self.config_args.device)
        }

        self._object_luminance_ekf_buffers = self._object_luminance_ekf_update(
            self._object_luminance_ekf_buffers,
            self._object_luminance_from_fast_path,
            {'meas_dict': meas_dict,
             'custom_measurement_noise': custom_measurement_noise})
        
    def dump_states(self,
                    objdata_ix : pd.DataFrame,
                    ix : int = -1):
        """Dump states, ground truth and metadata of this filter (bank) to file"""
        dump_dict = {}

        dump_dict['state_means'] = self._object_luminance_ekf_buffers['state_mean'].cpu().numpy()
        dump_dict['state_covs'] = self._object_luminance_ekf_buffers['state_cov'].cpu().numpy()

        dump_dict['luminances_gt'] = objdata_ix["lum"].values

        if ix == -1:
            dump_filename = str(self.config_args.experiment_dir / 'object_luminance_filter_states.pkl')
            logging.warning(f'No index provided for dumping object luminance filter states. Dumping to {dump_filename}')
        else:
            dump_filename = str(self.config_args.experiment_dir / f'object_luminance_filter_states_{ix}.pkl')
        
        with open(dump_filename, 'wb') as f:
            pickle.dump(dump_dict, f)
        
    
    def visualize(self,
                  objdata_ix : pd.DataFrame,  # for object location and size info
                  img_size : Tuple[int, int], # for canvas size
                  ix : int = -1) -> None:
        """Visualize the object luminance filter"""

        visu_config = self.config_args.visu_config
        if (visu_config.plot and 
            visu_config.plot_level.value >= 
            visu_config.PlotLevel.BASIC.value):
            
            # Get mean
            object_luminances = self.get_object_luminance_mean()

            if (ix % 10 == 0):
                logging.debug(f'{ix}: {object_luminances = }')

            # Get object data from objdata_ix
            object_locs = objdata_ix["loc"].values
            object_sizes = objdata_ix["size"].values

            # Make sure the number of objects match
            assert object_luminances.shape[0] == object_locs.shape[0]
            assert object_luminances.shape[0] == object_sizes.shape[0]
            # NOTE: it is assumed the order of objects in object_luminances
            # matches that of object_locs and object_sizes!

            # Create a gray canvas where luminances will be in range [0, 255]
            canvas = np.zeros(img_size, dtype=np.uint8) + (255 // 2)

            # Draw objects
            for jx in range(object_luminances.shape[0]):
                # Get object location and size
                object_loc = (object_locs[jx] * np.array(img_size)).astype(np.int32)
                object_size = object_sizes[jx] * img_size[0]

                # Get object luminance and 
                # convert from [-1, 1] to [0, 255]
                object_luminance = int((object_luminances[jx] + 1) / 2 * 255)

                # Draw the object
                cv2.circle(canvas,
                           center=tuple(object_loc),
                           radius=int(object_size/2),
                           color=object_luminance,
                           thickness=-1,
                           lineType=cv2.LINE_AA)
                
            # Write canvas to disk
            luminance_mean_stem_name = visu_config.files_config.object_luminance.replace("*", str(ix))
            cv2.imwrite(str(self.config_args.experiment_dir / luminance_mean_stem_name),
                        canvas)
            
        # TODO: Add more advanced plots, especially for covariance
        # print(f"{ix}: {self.get_object_state_mean() = }")
        # print(f"{ix}: {self.get_object_state_cov() = }")

        

