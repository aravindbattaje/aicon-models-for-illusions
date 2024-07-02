# Author: Aravind Battaje

import logging

from typing import Tuple
from configs import ExperimentConfig

import numpy as np
import pandas as pd
import cv2
import torch
from torch.func import vmap

from all_your_bayes.filters import ( ImplicitMeasurementModel, MIMEKF )

from scipy.spatial import KDTree

from interconnections import object_motion_lumderivs_constraint
from interconnections import object_luminance_constancy_constraint

class ObjectMotionFilter:
    def __init__(self, 
                 config_args: ExperimentConfig,
                 num_objects: int,
                 num_max_neighbors: int = 2,
                 dist_thresh_neighbor: float = 0.15 # normalized distance
                 ):
        
        self.config_args = config_args
        self.num_objects = num_objects
        self.num_max_neighbors = num_max_neighbors
        self.dist_thresh_neighbor = dist_thresh_neighbor

        # Base model for object motion filter
        class ObjectMotionEKF(MIMEKF):
            def __init__(self):
                """State is [x, y, x_dot, y_dot]"""
                super().__init__(state_dim=4)

                self.set_static_motion_noise(
                    torch.diag(
                        torch.tensor([1e-3, 1e-3, 1e-1, 1e-1])
                        ))
                
            def motion_model(self, x, u) -> torch.Tensor:
                """Straight-forward constant velocity model"""
                dt = u[0]
                x_pos = x[0]
                y_pos = x[1]
                x_dot = x[2]
                y_dot = x[3]

                x_pos_next = x_pos + x_dot * dt
                y_pos_next = y_pos + y_dot * dt
                x_dot_next = x_dot
                y_dot_next = y_dot

                return torch.stack(
                    [x_pos_next, y_pos_next, 
                     x_dot_next, y_dot_next])
            
        # Measurement from object data
        class ObjectMotionFromObjectData(ImplicitMeasurementModel):
            def __init__(self):
                """Measurement is [x, y],
                State is [x, y, x_dot, y_dot]"""
                super().__init__(state_dim=4,
                                 meas_config={'xy_pos': 2},
                                 outlier_rejection_enabled=False)
                
            def implicit_measurement_model(self, x, meas_dict) -> torch.Tensor:
                """One-to-one mapping in position"""

                x_pos = x[0]
                y_pos = x[1]
                meas_x_pos = meas_dict['xy_pos'][0]
                meas_y_pos = meas_dict['xy_pos'][1]

                # One-to-one mapping means
                # x_pos = meas_x_pos, y_pos = meas_y_pos
                # So, constraint is simply
                # x_pos - meas_x_pos = 0,
                # y_pos - meas_y_pos = 0
                return torch.stack(
                    [x_pos - meas_x_pos, y_pos - meas_y_pos])
            
        # Measurement from luminance and fast path
        class ObjectMotionFromLuminanceAndFastPath(ImplicitMeasurementModel):
            def __init__(self):
                """Measurements are
                    1) [lum, del_lum] from luminance filter
                    2) [dldt] (partial derivative) from fast path
                State is [x, y, x_dot, y_dot]"""

                # TODO check outlier rejection and its parameters!
                super().__init__(state_dim=4,
                                 meas_config={'object_luminance': 2,
                                              'partial_l_partial_t': 1},
                                    outlier_rejection_enabled=True)
                
            def implicit_measurement_model(self, x, meas_dict) -> torch.Tensor:
                meas_lum = meas_dict['object_luminance'][0]
                meas_del_lum = meas_dict['object_luminance'][1]

                meas_dldt = meas_dict['partial_l_partial_t']

                # NOTE: The luminance is taken directly as the spatial gradient!
                # For this to work, the luminance should be zero-centered!
                # That is, gray is 0, white is +ve, black is -ve
                approx_dldx = meas_lum # radial symmetry
                approx_dldy = meas_lum # radial symmetry
                approx_dldX = torch.stack([approx_dldx, approx_dldy])

                dXdt = x[2:] # x_dot, y_dot

                constraint = object_motion_lumderivs_constraint(
                    dXdt, approx_dldX, meas_dldt, meas_del_lum)
                # constraint = object_luminance_constancy_constraint(
                #     dXdt, approx_dldX, meas_dldt)
                
                return torch.atleast_1d(constraint)

            
        # Measurement from neighbors
        class ObjectMotionFromNeighbors(ImplicitMeasurementModel):
            def __init__(self,
                         num_neighbors: int = self.num_max_neighbors):
                """Measurement is [x_dot, y_dot] of neighbors,
                State is [x, y, x_dot, y_dot]"""
                meas_config = {f'motion_neighbor_{i}': 2 
                               for i in range(num_neighbors)}
                self.num_neighbors = num_neighbors
                
                super().__init__(state_dim=4,
                                 meas_config=meas_config,
                                 outlier_rejection_enabled=True,
                                 outlier_threshold=1e-3)
                
            def implicit_measurement_model(self, x, meas_dict) -> torch.Tensor:
                """Aggregate of neighbor's motion should be 
                similar to this object's motion"""
                    
                xy_dot = x[2:]

                meas_neighbor_xy_dot = torch.stack([
                    meas_dict[f'motion_neighbor_{i}']
                    for i in range(self.num_neighbors)])
            
                # For each neighbor, the constraint is that this
                # filter should have a similar motion. 
                # In other words,
                # for each neighbor, 
                #   Option 1, this_xy_dot - neighbor_xy_dot = 0
                #   Option 2, sum(this_xy_dot - neighbor_xy_dot) = 0
                # Both should be equivalent to sequential update with
                # each neighbor's motion, but given a few (one to tens?) neighbors,
                # this should be more efficient
                diff_xy_dot = (xy_dot.unsqueeze(0) - meas_neighbor_xy_dot)
                # print(diff_xy_dot)

                # Option 1:
                # This results in a very "tall" constraint
                # which means that the Jacobians in the Kalman filter
                # will be tall and skinny, which may not be good
                # when there are too many measurements
                # constraint = diff_xy_dot.flatten()

                # Option 2:
                # This results in a "short" constraint
                # So naively, this should be faster in the Kalman update
                constraint = diff_xy_dot.sum(dim=0)

                return constraint
            

        # Instances of base model and measurement models
        self._object_motion_ekf = ObjectMotionEKF().to(self.config_args.device)
        self._object_motion_from_object_data = ObjectMotionFromObjectData().to(self.config_args.device)
        self._object_motion_from_luminance_and_fast_path = ObjectMotionFromLuminanceAndFastPath().to(
            self.config_args.device)
        self._object_motion_from_neighbors = ObjectMotionFromNeighbors().to(self.config_args.device)

        # Buffer template for the base model
        _object_motion_ekf_base_model_buffers = dict(self._object_motion_ekf.named_buffers())

        # Some asserts to make sure downstream won't be affected
        # if implementation of MIMEKF changes
        assert 'state_mean' in _object_motion_ekf_base_model_buffers
        assert 'state_cov' in _object_motion_ekf_base_model_buffers

        # Actual buffers (filter bank) for all objects of this filter
        self._object_motion_ekf_buffers = {
            'state_mean': _object_motion_ekf_base_model_buffers['state_mean'].repeat(
                self.num_objects, 1),
            'state_cov': _object_motion_ekf_base_model_buffers['state_cov'].repeat(
                self.num_objects, 1, 1)
        }

        # vmapped EKF functions over the filter bank
        self._object_motion_ekf_predict = vmap(
            self._object_motion_ekf.functional_call_to_predict,
            in_dims=(0, None), # map buffers; nomap u
            out_dims=0)
        self._object_motion_ekf_update = vmap(
            self._object_motion_ekf.functional_call_to_update_with_specific_meas,
            in_dims=(0, None, 0), # map buffers; nomap measurement model; map measurements
            out_dims=0)
        
    def get_object_position_mean(self) -> torch.Tensor:
        """Get the mean of the object position filter"""
        return self._object_motion_ekf_buffers['state_mean'][:, :2]
    
    def get_object_position_cov(self) -> torch.Tensor:
        """Get the covariance of the object position filter"""
        return self._object_motion_ekf_buffers['state_cov'][:, :2, :2]
    
    def get_object_motion_mean(self) -> torch.Tensor:
        """Get the mean of the object motion filter"""
        return self._object_motion_ekf_buffers['state_mean'][:, 2:]
    
    def get_object_motion_cov(self) -> torch.Tensor:
        """Get the covariance of the object motion filter"""
        return self._object_motion_ekf_buffers['state_cov'][:, 2:, 2:]
    
    def init_states(self, objdata_init : pd.DataFrame) -> None:
        """Initialize the states of all objects in the filter"""
        loc_as_np = np.stack(objdata_init["loc"])
        xy_pos = torch.tensor(
            loc_as_np, dtype=torch.float32).to(self.config_args.device)
        self._object_motion_ekf_buffers['state_mean'][:, :2] = xy_pos
        self._object_motion_ekf_buffers['state_mean'][:, 2:] = 0.0
    
    def predict(self, 
                dt : float = 1, 
                ix : int = -1) -> None:
        """Apply prediction for all objects in the filter"""
        self._object_motion_ekf_buffers = self._object_motion_ekf_predict(
            self._object_motion_ekf_buffers,
            {'u': torch.tensor([dt]).to(self.config_args.device)})
        
    def update_from_objdata(self,
                            objdata: pd.DataFrame,
                            ix : int = -1) -> None:
        """Update all objects in filter from object data"""
        loc_as_np = np.stack(objdata["loc"])
        xy_pos = torch.tensor(
            loc_as_np, dtype=torch.float32).to(self.config_args.device)
        meas_dict = {
            'xy_pos': xy_pos
        }
        custom_measurement_noise = {
            # NOTE 1 not supposing cross-correlation between x and y
            # NOTE 2 1e-4 as multiplier is reasonable => 
            #        x-y position in normalized coordinates [0, 1] 
            #        is known with a std of 1e-2. If the ONLY input to motion filter
            #        is from object data, then the position estimates HAVE to be
            #        artifically simulated to have really high confidence
            'xy_pos': torch.ones_like(xy_pos) * 1e-4
        }
        self._object_motion_ekf_buffers = self._object_motion_ekf_update(
            self._object_motion_ekf_buffers,
            self._object_motion_from_object_data,
            {'meas_dict': meas_dict,
             'custom_measurement_noise': custom_measurement_noise})
        
    def update_from_neighbors(self,
                              ix : int = -1) -> None:
        # TODO add doc

        # Get the object positions
        obj_positions_np = self.get_object_position_mean().cpu().numpy()

        # Construct a tree and query for neighbors within the same tree
        obj_positions_tree = KDTree(obj_positions_np)
        obj_dists, obj_ixs = obj_positions_tree.query(
            obj_positions_np,
            distance_upper_bound=self.dist_thresh_neighbor,
            k=self.num_max_neighbors + 1) # +1 for self
        
        # obj_dists will have a shape of (num_objects, num_neighbors + 1)
        # obj_ixs will have a shape of (num_objects, num_neighbors + 1)
        # the first column of obj_dists and obj_ixs will correspond to
        # self and hence distance to self should be zero, and ix should be self
        # And distances that beyond distance threshold will be np.inf

        # Filter those objects that have ALL neighbors within the distance threshold
        where_valid = np.isfinite(obj_dists.sum(axis=-1))
        if where_valid.sum() == 0:
            # No valid objects, return
            return
        obj_dists_valid = obj_dists[where_valid]
        obj_ixs_valid = obj_ixs[where_valid]

        # Log objects that will be updated (without its neighbor ids)
        logging.debug(f'motion_neighbor_update @ {ix}: valid objs: {obj_ixs_valid[:, 0]}')

        # NOTE: in the future, it might be useful to use information from 
        # distances as well, perhaps as weights. An initial attempt showed
        # that blindly increasing the strength of constraint from neighbors
        # goes a long way, and in conjunction with a very small number of 
        # neigbors, that is ok!

        # Construct measurement and noise dictionary for valid objects
        meas_dict, custom_measurement_noise = {}, {}
        for it in range(self.num_max_neighbors):
            neighbor_ix = obj_ixs_valid[:, it + 1]
            neighbor_vel_mean = self.get_object_motion_mean()[neighbor_ix]
            neighbor_vel_cov = self.get_object_motion_cov()[neighbor_ix]
            meas_dict[f'motion_neighbor_{it}'] = neighbor_vel_mean
            custom_measurement_noise[f'motion_neighbor_{it}'] = neighbor_vel_cov

        # Get the filter buffers that corresponds to valid objects
        object_motion_ekf_buffers_for_neighbors = {
            'state_mean': self._object_motion_ekf_buffers['state_mean'][where_valid],
            'state_cov': self._object_motion_ekf_buffers['state_cov'][where_valid]
        }

        # Update the filter buffers for valid objects
        object_motion_ekf_buffers_for_neighbors = self._object_motion_ekf_update(
            object_motion_ekf_buffers_for_neighbors,
            self._object_motion_from_neighbors,
            {'meas_dict': meas_dict,
             'custom_measurement_noise': custom_measurement_noise})
        
        # Put back the updated filter buffers into the filter bank
        self._object_motion_ekf_buffers['state_mean'][where_valid] = (
            object_motion_ekf_buffers_for_neighbors['state_mean'])
        self._object_motion_ekf_buffers['state_cov'][where_valid] = (
            object_motion_ekf_buffers_for_neighbors['state_cov'])


    def update_from_luminance_and_fast_path(
            self,
            object_luminance_means,
            object_luminance_covs,
            objdata : pd.DataFrame, # for dldt info
            ix : int = -1) -> None:
        """Update all objects in this filter (bank) from 
        luminance filter and fast path"""

        meas_dict = {
            'object_luminance': object_luminance_means,
            'partial_l_partial_t': torch.tensor(
                objdata["partial_l_partial_t"].values, dtype=torch.float32).to(self.config_args.device)
        }
        custom_measurement_noise = {
            # NOTE 1: during the initial implementation, it became clear that this interconnection
            # needs to be down-regulated, mainly by modulating the noise of 
            # noise of object_luminance  measurement. Without this, the network would become unstable
            # NOTE 2: On Jan 24, this is permanently down-regulated for stable network.
            # There may be other ways to reduce influence of an interconnection, but this is the simplest
            'object_luminance': torch.diagonal(object_luminance_covs, dim1=-2, dim2=-1) * 1e8,
            'partial_l_partial_t': torch.tensor([1e0]).repeat(
                self.num_objects, 1).to(self.config_args.device)
        }

        self._object_motion_ekf_buffers = self._object_motion_ekf_update(
            self._object_motion_ekf_buffers,
            self._object_motion_from_luminance_and_fast_path,
            {'meas_dict': meas_dict,
             'custom_measurement_noise': custom_measurement_noise})

    def visualize(self,
                  objdata_ix : pd.DataFrame,  # for object size info
                  img_size : Tuple[int, int], # for canvas size
                  ix : int = -1) -> None:
        """Visualize the object motion filter"""
        
        visu_config = self.config_args.visu_config
        if (visu_config.plot and 
            visu_config.plot_level.value >= 
            visu_config.PlotLevel.BASIC.value):

            # Get the means
            object_positions = self.get_object_position_mean().cpu().numpy()
            object_motions_xy = ( # in pixels
                self.get_object_motion_mean() * 
                torch.tensor(img_size, device=self.config_args.device).reshape(1, 2))

            # HACK in case GT dXdt needs to visualized
            # Then uncomment below, but also supply this info in objdata_ix!
            # object_motions_xy = (
            #     torch.tensor(np.stack(objdata_ix["dXdt"].values)) * 
            #     torch.tensor(img_size, device=self.config_args.device).reshape(1, 2))

            # Get the object sizes
            object_sizes = objdata_ix["size"].values

            # Make sure objdata sizes and filter bank match up in numbers
            assert object_positions.shape[0] == object_sizes.shape[0]
            assert object_motions_xy.shape[0] == object_sizes.shape[0]
            # NOTE: it is assumed the order of objects match up!
            
            # Convert object motions to polar for hsv based visualization
            object_motions_mag = torch.norm(object_motions_xy, dim=-1).cpu().numpy()
            object_motions_dir = torch.atan2(object_motions_xy[:, 1], 
                                             object_motions_xy[:, 0]).cpu().numpy()
            object_motions_hue = ((object_motions_dir + np.pi) / (2 * np.pi) * 179)
            object_motions_sat = np.ones_like(object_motions_hue) * 255 # full saturation
            VAL_MULTIPLIER = 100
            object_motions_val = np.clip(object_motions_mag * VAL_MULTIPLIER, 0, 255)
            object_motions_hsv = np.stack([object_motions_hue, 
                                           object_motions_sat, 
                                           object_motions_val], axis=-1)
            
            # Create a blank canvas (in HSV space!)
            canvas = np.zeros((*img_size, 3), dtype=np.uint8)

            # Draw the objects
            for jx in range(object_positions.shape[0]):
                # Get the object position and size
                obj_pos = object_positions[jx] * np.array(img_size)
                obj_size = object_sizes[jx] * img_size[0]

                # Draw the object
                cv2.circle(canvas, 
                           center=tuple(obj_pos.astype(np.int32)), 
                           radius=int(obj_size / 2),
                           color=tuple(
                               object_motions_hsv[jx].astype(np.uint8).tolist()),
                           thickness=-1,
                           lineType=cv2.LINE_AA)
                
            # Convert to BGR for cv2
            canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_HSV2BGR)

            # Write to disk
            motion_mean_stem_name = visu_config.files_config.object_motion.replace("*", str(ix))
            cv2.imwrite(str(self.config_args.experiment_dir / motion_mean_stem_name), 
                        canvas_bgr)


        # TODO - Visualize the covariance as well
        # print(f"{ix}: {self.get_object_motion_cov() = }")
        # motion_cov_det = torch.det(self.get_object_motion_cov())
        # print(f"{ix}: {motion_cov_det.min()=}, {motion_cov_det.max()=}, {motion_cov_det.mean()=}")
