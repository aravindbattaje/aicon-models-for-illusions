import numpy as np
import cv2
from identify_star_shapes import detect_single_star_shapes, star_shapes_enum, masks

class SingleShapeKF():
    def __init__(self, id_name, default_motion_noise=2.5):
        self.sta = np.zeros(2) # Center X and Y
        self.cov = np.eye(2)
        self.id_name = id_name

        self._default_motion_noise = np.eye(2) * default_motion_noise
        self._default_meas_noise = np.eye(2) * 0.1

    def process(self, meas=None, motion_noise=None, meas_noise=None):
        ##### Predict

        # self.sta = Unchanged
        chosen_motion_noise = motion_noise if motion_noise is not None else self._default_motion_noise
        self.cov = self.cov + chosen_motion_noise

        if meas is not None:
            ###### Update
            chosen_meas_noise = meas_noise if meas_noise is not None else self._default_meas_noise
            kalman_gain = np.dot(self.cov, np.linalg.inv(self.cov + chosen_meas_noise))
            self.sta = self.sta + np.dot(kalman_gain, meas - self.sta)
            self.cov = self.cov - np.dot(kalman_gain, self.cov)

    @property
    def state(self):
        return self.sta
    
    @property
    def name(self):
        return self.id_name

class StarShapeKF():
    def __init__(self, default_motion_noise=2.5):
        self.filters = []
        # Process noise of each single-shape filter
        self.default_motion_noise = default_motion_noise

    def process(self, meas_img, meas_color=None, shape_delete_threshold=5):
        identified_shapes_from_direct_img = detect_single_star_shapes(meas_img)

        identified_shapes_from_color = None
        if meas_color is not None:
            color_state_img, color_state_cov = meas_color
            # Thresholding saturation channel of color filter as a proxy for
            # value channel from original image. This maybe problematic
            # because this simplification effectively ignores the potentially different
            # value values in the intersection of two stars. Maybe weight
            # with color_state_cov later?
            color_state_img_sat = cv2.threshold(color_state_img[:, :, 1], 2, 255, cv2.THRESH_BINARY)[1]
            identified_shapes_from_color = detect_single_star_shapes(color_state_img_sat)
        
        DIST_THRESHOLD = 10
        updated_filters = []
        for shape in identified_shapes_from_direct_img:
            shape_type = star_shapes_enum[shape[0]]
            shape_type_generic = shape_type.split('_')[0]
            shape_center = np.array(shape[1])
            shape_dist = shape[2]
            # print(shape_dist)

            filt_names = self._get_filter_names()
            
            # If an identified shape already exists,
            # don't create a new one, but update that  
            if shape_type_generic not in filt_names:
                new_filter_ix = self._create_new_filter_and_process(shape_type_generic, shape_center)
                updated_filters.append(new_filter_ix)
            else:
                for ix, filt in enumerate(self.filters):
                    if filt.name == shape_type_generic:
                        # If same shape found significantly far from previously
                        # known, create a new one
                        if np.linalg.norm(filt.state - shape_center) > DIST_THRESHOLD:
                            new_filter_ix = self._create_new_filter_and_process(shape_type_generic, shape_center)
                            updated_filters.append(new_filter_ix)
                        else:
                            motion_noise_diag = np.diag(filt._default_motion_noise) # Default

                            # If color filter agrees with some shapes, then 
                            # don't forget shape very soon
                            if identified_shapes_from_color is not None:
                                for shape_from_color in identified_shapes_from_color:
                                    shape_from_color_type = star_shapes_enum[shape_from_color[0]]
                                    shape_from_color_type_generic = shape_from_color_type.split('_')[0]
                                    shape_from_color_center = np.array(shape_from_color[1])

                                    if shape_type_generic == shape_from_color_type_generic and \
                                        np.linalg.norm(shape_center - shape_from_color_center) <= DIST_THRESHOLD:
                                        # When same shape is found in color,
                                        # heavily reduce the motion noise
                                        motion_noise_diag = motion_noise_diag / 50

                            # This scaling is to bring the shape distances 
                            # to the same scaling as motion noise
                            # Of course as other scaling factors, at the end 
                            # of the day, this is arbitrary!
                            SHAPE_DIST_SCALING = 1e0

                            # The shape distance scaling applies
                            # when shapes (effectively outlines) are presented that are
                            # modified from the "original" shape, such as 
                            # rotation or size changes
                            motion_noise_diag = motion_noise_diag + shape_dist * SHAPE_DIST_SCALING

                            filt.process(
                                meas=shape_center,
                                motion_noise=np.diag(motion_noise_diag))
                            updated_filters.append(ix)

        # All un-"updated" filters are predicted
        for ix, filt in enumerate(self.filters):
            if ix not in updated_filters:
                # NOTE shape distance scaling not applied here
                # as by construction, colors (from initial stimulus)
                # are assumed to be given in the "original" shape
                # without any modifications.
                motion_noise_diag = np.diag(filt._default_motion_noise)

                # If color filter agrees with some shapes,
                # prolong the fading of it in memory
                if identified_shapes_from_color is not None:
                    for shape_from_color in identified_shapes_from_color:
                        shape_from_color_type = star_shapes_enum[shape_from_color[0]]
                        shape_from_color_type_generic = shape_from_color_type.split('_')[0]
                        shape_from_color_center = np.array(shape_from_color[1])

                        if filt.name == shape_from_color_type_generic and \
                            np.linalg.norm(filt.sta - shape_from_color_center) <= DIST_THRESHOLD:
                            motion_noise_diag = motion_noise_diag / 5

                filt.process(
                    meas=None,
                    motion_noise=np.diag(motion_noise_diag))

        # If tracked shapes are beyond a certain threshold,
        # then delete that from memory
        filtered_filters = []
        DELETE_THRESHOLD = shape_delete_threshold
        for filt in self.filters:
            if np.linalg.norm(filt.cov) < DELETE_THRESHOLD:
                filtered_filters.append(filt)
        self.filters = filtered_filters

    def get_tracked_shapes(self):
        return self._get_filter_names(), self._get_filter_states_and_confidences()

    @staticmethod
    def get_masks_for_shapes(names, centers, img_size):
        assert len(names) == len(centers)
        raw_masks = [masks[name] for name in names]
        toplefts = [(center-np.array(mask.shape)/2).astype(int) for center, mask in zip(centers, raw_masks)]
        full_masks = []
        for ix in range(len(names)):
            full_mask = np.zeros(img_size, dtype=np.uint8)
            full_mask[
                toplefts[ix][0]:toplefts[ix][0]+raw_masks[ix].shape[0],
                toplefts[ix][1]:toplefts[ix][1]+raw_masks[ix].shape[1]
                ] = raw_masks[ix]
            full_masks.append(full_mask)
        
        return full_masks

    def _get_filter_names(self):
        ret = []
        for filt in self.filters:
            ret.append(filt.name)
        return ret

    def _get_filter_states_and_confidences(self):
        ret = []
        for filt in self.filters:
            ret.append((filt.sta, np.linalg.norm(filt.cov)))
        return ret

    def _create_new_filter_and_process(self, name, meas):
        ret_ix = len(self.filters)
        self.filters.append(SingleShapeKF(name, self.default_motion_noise))
        # The motion noise for this first step is deliberately made pretty high
        # so as to adapt to the measurement as quickly. If motion noise
        # is too low here, it'll take a moment to go from zeros to meas value
        # The correct way to go about this is of course to initialize the state
        # at the measurement. But this HACK works for now, and there's no need
        # need to do it the "right way" for this use case.
        self.filters[ret_ix].process(meas, motion_noise=np.eye(2) * 5.0)
        return ret_ix

if __name__ == "__main__":
    starShapeKF_test = StarShapeKF()
    img_all = cv2.imread('initial_stimulus.PNG')
    img_plus = cv2.imread('outline_1.PNG')
    img_cross = cv2.imread('outline_2.PNG')

    starShapeKF_test.process(img_all)
    starShapeKF_test.process(img_all)
    starShapeKF_test.process(img_plus)
    starShapeKF_test.process(img_plus)
    starShapeKF_test.process(img_cross)
    print(starShapeKF_test.get_tracked_shapes())

