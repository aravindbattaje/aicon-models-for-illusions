import jax
import jax.numpy as jnp
import numpy as onp

class PixelColorKF():
    # State = hue and saturation (2 dimensions)
    # _default_motion_noise = np.eye(2) * 5
    # _default_meas_noise = np.eye(2)
    
    # sta --> np.zeros(2)
    # cov --> np.eye(2)

    # NOTE although the correct way to jit
    # would be to jit a static method
    # That is @jax.jit, @staticmethod
    # JAX doesn't think staticmethod is callable
    # So doing @staticmethod, @jax.jit instead
    @staticmethod
    @jax.jit
    def process(in_sta, in_cov, meas, motion_noise, meas_noise):
        ##### Predict
        out_sta = in_sta # Unchanged
        out_cov = in_cov + motion_noise

        ###### Update
        kalman_gain = jnp.dot(out_cov, jnp.linalg.inv(out_cov + meas_noise))
        out_sta = out_sta + jnp.dot(kalman_gain, meas - out_sta)
        out_cov = out_cov - jnp.dot(kalman_gain, out_cov)

        return out_sta, out_cov


class ImageColorKF():
    def __init__(self, img_size, meas_noise_scale=1, force_cpu=True, default_motion_noise_scale=5.0):
        self.height = img_size[0]
        self.width = img_size[1]

        if force_cpu:
            jax.config.update('jax_platform_name', 'cpu')

        self._default_motion_noise_scale = default_motion_noise_scale
        self.meas_noise_scale = meas_noise_scale

        self.filter_bank_stas = jnp.zeros((self.height * self.width, 2)) # (N, 2)
        self.filter_bank_covs = jnp.tile(
            jnp.eye(2) * self._default_motion_noise_scale,
            (self.height * self.width, 1, 1)) # (N, 2, 2)

        self.state_as_img_vector = jnp.empty((self.height * self.width, 3))
        self.state_covtrace_vector = jnp.empty(self.height * self.width)

    def process(self, meas_img_hsv, meas_shape_feedback=None):
        meas_img_hsv_vector = meas_img_hsv.reshape(-1, 3)
        if meas_shape_feedback is None:
            motion_noise_scale_vector = jnp.tile(self._default_motion_noise_scale, (meas_img_hsv_vector.shape[0], 1))
        else:
            motion_noise_scale_vector = meas_shape_feedback.reshape(-1, 1)

        vectorized_process = jax.vmap(self._process_for_each, (0, 0, 0, 0, None), (0, 0, 0, 0))

        # Sanity check! And to make it easy to debug vectorized code
        # Uncomment below and use this instead of vectorized_process()
        def pretending_to_be_vectorized_process(
            filter_bank_stas, filter_bank_covs,
            meas_img_hsv_vector, motion_noise_scale, 
            meas_noise_scale):
            for ix in range(filter_bank_stas.shape[0]):
                print(ix)
                ImageColorKF._process_for_each(
                    filter_bank_stas[ix], filter_bank_covs[ix],
                    meas_img_hsv_vector[ix],
                    motion_noise_scale[ix], meas_noise_scale)

        self.filter_bank_stas, self.filter_bank_covs, self.state_as_img_vector, self.state_covtrace_vector = vectorized_process(
            self.filter_bank_stas, self.filter_bank_covs,
            meas_img_hsv_vector, motion_noise_scale_vector,
            self.meas_noise_scale)


    @staticmethod
    @jax.jit
    def _process_for_each(
        in_sta, in_cov,
        meas_img_pixel_hsv,
        motion_noise_scale, meas_noise_scale):

        hue_and_sat = meas_img_pixel_hsv[:2]

        # Polar to cartesian coordinates
        hue_normed = hue_and_sat[0] / 255 * 2 * jnp.pi # [0, 2*pi]
        sat_normed = hue_and_sat[1] / 255 # [0, 1]
        meas = jnp.array([sat_normed * jnp.cos(hue_normed), sat_normed * jnp.sin(hue_normed)])

        # Strangely jnp.log10 breaks for 1e-100 even 
        # if that's in the float32 exponent range!
        # So trying with a lower value
        sat_norm_smooth = sat_normed + 1e-30
        scaling_factor = -jnp.log10(sat_norm_smooth) * meas_noise_scale
        # scaling_factor = max(scaling_factor, 0.01) # some epsilon
        scaling_factor = jnp.clip(scaling_factor, 0.01, None) # some epsilon
        meas_cov = jnp.eye(2) * scaling_factor

        motion_cov = jnp.eye(2) * motion_noise_scale

        out_sta, out_cov = PixelColorKF.process(in_sta, in_cov, meas, motion_cov, meas_cov)

        TWO_PI = 2 * jnp.pi
        state_x = out_sta[0]
        state_y = out_sta[1]
        state_norm = jnp.linalg.norm(out_sta)
        ret_state_as_img = jnp.array((
            ((jnp.arctan2(state_y, state_x) + TWO_PI) % TWO_PI) / TWO_PI * 255, # hue: [0, 255]
            state_norm * 255, # sat: [0, 255],
            0.))

        # Cartesian to Polar Jacobian to compute covariance properly
        state_norm += 1e-100 # To prevent degeneracy (especially in the beginning)
        cartesian_to_polar_jac = jnp.array(
            [[state_x/state_norm, state_y/state_norm], [-state_y/state_norm**2, state_x/state_norm**2]])
        state_cov = jnp.matmul(
            cartesian_to_polar_jac, jnp.matmul(out_cov, cartesian_to_polar_jac.T))
        ret_state_cov = jnp.linalg.norm(state_cov)        
        # ret_state_cov = jnp.linalg.norm(out_cov) * 1e1        

        return out_sta, out_cov, ret_state_as_img, ret_state_cov

    def get_current_state_as_img(self):
        # NOTE: Returns zeros in value channel
        state_as_img = onp.asarray(
            self.state_as_img_vector.reshape(self.height, self.width, 3), dtype=jnp.uint8)
        return state_as_img

    def get_current_state_covs(self):
        state_covs = onp.asarray(self.state_covtrace_vector.reshape(self.height, self.width))
        return state_covs


if __name__ == "__main__":
    imageKF_test = ImageColorKF((2, 3))
    test_img_hsv = jnp.arange(2*3*3).reshape(2, 3, 3)
    imageKF_test.process(test_img_hsv)
    print(imageKF_test.get_current_state_as_img())
