# Author: Aravind Battaje <battaje@tu-berlin.de>
# Date: 2023-09-05

from abc import ABC, abstractmethod

import torch
from torch.nn import Module
from torch.func import jacrev
from torch.func import functional_call

from typing import Dict, Optional

class ImplicitMeasurementModel(ABC, Module):
    """
    Abstract interface to define a measurement model using implicit function and
    optionally its Jacobian. This will be used by MIMEKF.

    Notation as in Thrun et al., Probabilistic Robotics
    """
    def __init__(self,
                 state_dim: int, meas_config: dict,
                 outlier_rejection_enabled=False,
                 outlier_threshold=1.0,
                 regularize_kalman_gain=False,
                 dtype=torch.float32) -> None:
        """
        Args: 
            state_dim: Dimension of the state this measurement model will be attached to
            meas_config: A dict of the form {'meas1': meas1_dim, 'meas2': meas2_dim, ...}
            dtype: Data type of the tensors
        """
        super().__init__()

        self._state_dim = state_dim # For any asserts (in future)
        
        self.meas_config = meas_config
        self.dtype = dtype

        # Initialize static measurement noise to identity for each measurement
        for key in self.meas_config.keys():
            self.register_buffer(
                f'_Q_{key}',
                torch.eye(self.meas_config[key], dtype=self.dtype),
                persistent=False)
            
        self.outlier_rejection_enabled = outlier_rejection_enabled
        self.register_buffer(
            'outlier_distance_threshold',
            torch.tensor(outlier_threshold, dtype=dtype),
            persistent=False)
        self.regularize_kalman_gain = regularize_kalman_gain
            
    def set_static_measurement_noise(self, meas_name: str, noise_cov: torch.Tensor) -> None:
        assert meas_name in self.meas_config.keys(), (
            f"Measurement name {meas_name} not found in {self.meas_config.keys()}")
        assert noise_cov.shape == (self.meas_config[meas_name], self.meas_config[meas_name]), (
            f"Measurement noise shape {noise_cov.shape} does not match {self.meas_config[meas_name]}")
        self.register_buffer(
            f'_Q_{meas_name}',
            noise_cov.to(self.dtype),
            persistent=False)
        setattr(self, f'_Q_{meas_name}', noise_cov.to(self.dtype))

    # TODO provide a convenience method to convert explicit to implicit
    # @staticmethod
    # def ext_to_imp(z):
    #     pass

    @abstractmethod
    def implicit_measurement_model(self, x, meas_dict):
        """MUST be implemented by the user."""
        raise NotImplementedError
    
    def _implicit_measurement_model_with_aux(self, x, meas_dict):
        """Helper function to use auxillary outputs of jacrev.

        This is so that implicit_measurement_model() doesn't have to be
        called twice."""
        ret = self.implicit_measurement_model(x, meas_dict)

        # While using jacrev() first output will be 
        # differentiated and second will be returned as is
        return ret, ret

    def implicit_measurement_model_eval_and_jac(self, x, meas_dict):
        """Override to implement own jacobian"""
        # NOTE this check works correctly in Python 3+ only
        assert meas_dict.keys() == self.meas_config.keys(), (
            'All measurements must be provided as mentioned in meas_config')
        jacobians, implicit_measurement_model_eval = jacrev(
            self._implicit_measurement_model_with_aux,
            argnums=(0, 1), # x and meas_dict (all measurements within the dict!)
            has_aux=True)(x, meas_dict)
        
        # NOTE following is a hacky code to ensure that the jacobians are atleast 2D
        # But it fails in the following:
        # For the following two cases, the jacobian will be a 1D tensor
        #   1) A function taking in a scalar as input and returning a vector
        #   2) A function taking in a vector as input and returning a scalar
        # and so it is impossible to tell the difference between the two
        # However, if the inputs are ensured to be atleast 1D, then the following
        # is not not necessary. Retaining this code for posterity.
        # H_t = torch.atleast_2d(jacobians[0])
        # F_t_dict = {}
        # for key in jacobians[1].keys():
        #     F_t_dict[key] = torch.atleast_2d(jacobians[1][key])
        # SO NOTE BIG TAKE AWAY: MAKE SURE INPUTS (meas) ARE ATLEAST 1D!
        
        H_t = jacobians[0]
        F_t_dict = jacobians[1]

        return H_t, F_t_dict, implicit_measurement_model_eval
    
    def forward(self):
        # Multiple measurement models constrain how
        # KF goes through normal iteration. So predict
        # and multiple updates maybe asynchronous.
        # So, don't allow forward calls!
        raise NotImplementedError


class MIMEKF(ABC, Module):
    """
    Abstract class for an extended Kalman filter that allows
    multiple implicit measurement models to be defined.

    Notation as in Thrun et al., Probabilistic Robotics
    """

    def __init__(self, state_dim, 
                 dtype=torch.float32):
        super().__init__()

        self._state_dim = state_dim
        self.dtype = dtype

        self.register_buffer('state_mean', torch.zeros(self._state_dim, dtype=dtype))
        self.register_buffer('state_cov', torch.eye(self._state_dim, dtype=dtype))

        # Initialize static process/motion noise to identity
        self.register_buffer(
            '_R',
            torch.eye(self._state_dim, dtype=self.dtype),
            persistent=False)


    @property
    def state_dim(self):
        return self._state_dim

    @abstractmethod
    def motion_model(self, x, u):
        raise NotImplementedError

    def motion_model_jac(self, x, u):
        """Autograd jacobian w.r.t state.

        Override to implement own jacobian"""
        return jacrev(self.motion_model, 0)(x, u)

    def set_static_motion_noise(self, noise_cov: torch.Tensor) -> None:
        assert noise_cov.shape == (self.state_dim, self.state_dim), (
            f"Motion noise shape {noise_cov.shape} does not match {self.state_dim}")
        setattr(self, '_R', noise_cov.to(self.dtype))

    def predict(self, u, custom_motion_noise=None):
        u = torch.atleast_1d(u) # Force scalar to be 1D
        self.state_mean = self.motion_model(self.state_mean, u)

        # NOTE following is a hacky code to ensure that the jacobians are atleast 2D
        # But it fails in a crucial way (refer to the comment in implicit_measurement_model_eval_and_jac())
        # Retaining following piece of code for posterity.
        # G_t = torch.atleast_2d(
        #     self.motion_model_jac(self.state_mean, u))
        G_t = self.motion_model_jac(self.state_mean, u)

        motion_noise = self._R if custom_motion_noise is None else custom_motion_noise
        self.state_cov = torch.matmul(G_t, torch.matmul(self.state_cov, G_t.t())) + motion_noise

    def functional_call_to_predict(self, buffers, kwargs):
        """Helper function to use functional_call for predict()

        The typical use case is to vmap over a bank of filters, where
        `filter_instance` is one instance of the filter, which will be
        stripped down to a functional form. The values of the filters must
        be stored in `buffers`. And the arguments to the predict() function
        must be passed as `kwargs`.
        
        Refer to forward() for more details.
        """
        args_to_be_passed = ( 'predict' )
        return functional_call(
            self, buffers, args_to_be_passed, kwargs)

    @staticmethod
    def _propagate_covariance(jacobian_matrix, covariance_matrix):
        """Helper function to propagate covariance."""
        return torch.matmul(jacobian_matrix, torch.matmul(covariance_matrix, jacobian_matrix.t()))

    def update_with_specific_meas(self, meas_dict,
                    implicit_meas_model: ImplicitMeasurementModel,
                    custom_measurement_noise: Optional[Dict] = None):
        
        assert meas_dict.keys() == implicit_meas_model.meas_config.keys(), (
            f'All measurements must be provided as mentioned in {implicit_meas_model} meas_config')
        if custom_measurement_noise is not None:
            assert meas_dict.keys() == custom_measurement_noise.keys(), (
                f'All measurements must be provided as mentioned in {custom_measurement_noise}')
            
        # Make sure scalar measurements are treated as 1D tensors
        for key in meas_dict.keys():
            meas_dict[key] = torch.atleast_1d(meas_dict[key])
        
        # The direct way would be to call implicit_measurement_model() and implicit_measurement_model_jac()
        # e.g., H_t, F_t = implicit_meas_model.implicit_measurement_model_jac(self.state_mean, meas)
        # But to save computation, we can use the auxillary 
        # outputs of jacrev() and both eval and compute Jacobian in one go
        H_t, F_t_dict, residual = implicit_meas_model.implicit_measurement_model_eval_and_jac(self.state_mean, meas_dict)

        # Below assert is not needed as F_t_dict should be produced from meas_dict
        # Still retaining in case in the future, F_t_dict is produced from some other source
        # assert F_t_dict.keys() == meas_dict.keys()
        
        K_part_1 = torch.matmul(self.state_cov, H_t.t())
        K_part_1_2 = torch.matmul(H_t, K_part_1)
        K_part_2 = K_part_1_2 # K_part_2 will get additional terms below
        for key in meas_dict.keys():
            if custom_measurement_noise is None:
                # NOTE cannot also have (or custom_measurement_noise[key] is None) in the if because
                # vmap doesn't broadcast over None within a dict!
                K_part_2 += torch.matmul(F_t_dict[key], torch.matmul(getattr(implicit_meas_model, f'_Q_{key}'), F_t_dict[key].t()))
            else:
                # Sometimes it is beneficial to send only the diagonal of the noise covariance
                # Especially when the measurement is very high dimensional (and assumed to be uncorrelated)
                # So, although this is a HACK, it should work for all known cases
                if custom_measurement_noise[key].ndim == 1:
                    # This can be memory intensive for really large measurement dimensions
                    # custom_measurement_noise[key] = torch.diag(custom_measurement_noise[key])
                    # So to mitigate that, this is mathematically equivalent to the else case below
                    # but only holds true for diagonal noise covariance!
                    K_part_2 += torch.matmul(F_t_dict[key] * custom_measurement_noise[key][None, :], F_t_dict[key].t())
                elif custom_measurement_noise[key].ndim > 2 or (
                        custom_measurement_noise[key].ndim == 2 and 
                        custom_measurement_noise[key].shape[0] != custom_measurement_noise[key].shape[1]):
                    # A block-diagonal matrix must be given!
                    # NOTE this is not tested very well, and there no asserts
                    # So use with caution!!
                    block_size = custom_measurement_noise[key].shape[-1]
                    
                    # Convert an n-D tensor to 3D tensor with first dimension being the batch
                    # over the actual 2D block diagonal matrices. This makes it independent of the
                    # outside vmapped/batched dimension
                    block_diagonal_custom_measurement_noise = custom_measurement_noise[key].reshape(
                        -1, block_size, block_size)
                    
                    # Chunk up the Jacobian matrix into blocks
                    F_t_blocked = F_t_dict[key].reshape(
                        block_diagonal_custom_measurement_noise.shape[0], -1, block_size)
                    
                    _propagate_covariance_block = torch.vmap(self._propagate_covariance, in_dims=(0, 0))(
                        F_t_blocked, block_diagonal_custom_measurement_noise)
                    
                    K_part_2 += torch.sum(_propagate_covariance_block, dim=0)
                else:
                    K_part_2 += self._propagate_covariance(F_t_dict[key], custom_measurement_noise[key])
        
        K_part_2 = torch.atleast_2d(K_part_2) # in case state is 1D 

        if implicit_meas_model.regularize_kalman_gain:
            K_part_2 += 1e-6 * torch.eye(K_part_2.shape[0],
                                         dtype=self.dtype,
                                         device=self.state_mean.device)
        try:
            K_part_2_inv = torch.inverse(K_part_2)
        except RuntimeError as e:
            # TODO convert this to log() instead of print()            
            print(f"WARN: Kalman update was not possible as {e}. Filter should (normally) recover soon.")
            # HACK resetting covariances. Maybe a more systematic approach is warranted
            self.set_state(torch.zeros_like(self.state[0]))
            return

        kalman_gain = torch.matmul(K_part_1, K_part_2_inv)

        kalman_gain = torch.atleast_2d(kalman_gain) # in case state is 1D

        # TODO: Write down WHY MINUS instead of PLUS
        innovation = -residual

        innovation = torch.atleast_1d(innovation)

        if implicit_meas_model.outlier_rejection_enabled:
            innovation_distance = torch.sqrt(
                torch.matmul(innovation, torch.matmul(K_part_2_inv, innovation.t())))

            # Don't update if outlier detected
            # The classic way would be to use control flow like this:
            # if innovation_distance > self.outlier_distance_threshold:
            #     return
            # But this is not vmap friendly. So, use torch.where instead:            
            innovation = torch.where(
                innovation_distance > implicit_meas_model.outlier_distance_threshold,
                torch.zeros_like(innovation), innovation)
            kalman_gain = torch.where(
                innovation_distance > implicit_meas_model.outlier_distance_threshold,
                torch.zeros_like(kalman_gain), kalman_gain)

        self.state_mean = self.state_mean + torch.matmul(kalman_gain, innovation)
        self.state_cov = self.state_cov - torch.matmul(torch.matmul(kalman_gain, H_t), self.state_cov)

    def functional_call_to_update_with_specific_meas(self, buffers, implicit_meas_model, kwargs):
        args_to_be_passed = ('update_with_specific_meas', implicit_meas_model)
        return functional_call(
            self, buffers, args_to_be_passed, kwargs)

    def forward(self, type_of_compute, *args, **kwargs):
        # Multiple measurement models constrain how
        # KF goes through normal iteration. So predict
        # and multiple updates maybe asynchronous.
        # So instead of simply doing a predict() and update(),
        # allow the user to specify what to do as type_of_compute

        # Why not simply call the respective predict() and update() directly?
        # Well, functional_calls under torch.func only allow forward() calls
        # That's why the user specifies what to do as type_of_compute
        # And the parameters that go to _those_ functions need
        # to be passed as args and kwargs
        # NOTE:
        #   -Things that are meant to be mapped over vector 
        #   (e.g., batch dimension) need to be passed as kwargs
        #   Things that are meant to be single instance 
        #   (e.g., single instance of measurement model) need to be passed as args
        #
        # Also NOTE there are no complicated checks/asserts for args and kwargs!
        # So use with care!
        if type_of_compute == 'predict':
            self.predict(kwargs['u'], kwargs.get('custom_motion_noise', None))
        elif type_of_compute == 'update_with_specific_meas':
            # NOTE only first argument in args considered
            self.update_with_specific_meas(kwargs['meas_dict'], args[0], kwargs.get('custom_measurement_noise', None))
        else:
            raise TypeError(f'Unknown type_of_compute {type_of_compute}.'
                            ' NOTE you can also call predict() and '
                            'update_with_specific_meas() directly (if not using functional calls).')
        
        # NOTE this return is not actually required for normal operation
        # as the internal state/buffers are updated 
        # But when vmapping, this is essential as it doesn't track updated buffers
        # The naive way would be to simply return dict(self.named_buffers())
        # But it is better to be explicit about persistent (only required) buffers
        return {
            'state_mean': self.state_mean,
            'state_cov': self.state_cov
        }
        
    @property
    def state(self):
        # Just a convenience method to return both mean and cov
        # if required. Otherwise, simply access the buffers directly
        return self.state_mean, self.state_cov

    def set_state(self, mean, cov=None):
        self.state_mean = mean
        self.state_cov = torch.eye(
            self._state_dim, dtype=self.dtype, device=self.state_mean.device) if cov is None else cov



if __name__ == "__main__":

    ###########################################################
    # Example usages works with PyTorch 2.0

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DEVICE = torch.device("cpu") # Force CPU

    ##############################
    # Single measurement model -- should work like normal EKF
    print("START comparison between MIMEKF and (normal) EKF")

    class dummy_MM_1(ImplicitMeasurementModel):
        def __init__(self) -> None:
            super().__init__(2, {'meas1': 1})

        def implicit_measurement_model(self, x, meas_dict):
            h_of_x = self.explicit_measurement_model(x)
            return meas_dict['meas1'] - h_of_x
        
        def explicit_measurement_model(self, x):
            z = x[0] + torch.sin(x[1])
            return z

    class dummy_MMEKF_1(MIMEKF):
        def __init__(self):
            super().__init__(2)

        def motion_model(self, x, u):
            ret = torch.empty_like(x)
            ret[0] = torch.sin(x[0])
            ret[1] = torch.cos(x[1]) + u
            return ret

    test_M1 = dummy_MM_1().to(DEVICE)
    test_E1 = dummy_MMEKF_1().to(DEVICE)

    test_input1 = torch.tensor([1.0]).to(DEVICE)
    test_meas1 = torch.tensor([1.5]).to(DEVICE)

    test_E1.predict(test_input1)
    test_E1.update_with_specific_meas({'meas1': test_meas1}, test_M1)

    print('Single measurement with MMEKF:')
    print(test_E1.state)

    from extended_kalman_filter import EKF

    class dummy_EKF_1(EKF):
        def __init__(self):
            super().__init__(2, 1)

        def motion_model(self, x, u):
            ret = torch.empty_like(x)
            ret[0] = torch.sin(x[0])
            ret[1] = torch.cos(x[1]) + u
            return ret

        def measurement_model(self, x):
            z = x[0] + torch.sin(x[1])
            return z

    control_E1 = dummy_EKF_1()

    # The old EKF supports only CPU and float64
    # So, convert to CPU (no-op if already CPU) and float64
    control_E1(
        test_input1.cpu().to(torch.float64),
        test_meas1.cpu().to(torch.float64))

    print('Vanilla EKF:')
    print(control_E1.state)
    print("END comparison between MIMEKF and (normal) EKF")
    print()
    ##############################

    ##############################
    # With multiple measurements

    print("START multiple measurements test with MIMEKF")

    # Measurement is position
    class dummy_MM_2_1(ImplicitMeasurementModel):
        def __init__(self) -> None:
            super().__init__(2, {'meas1': 1})
        
        def implicit_measurement_model(self, x, meas_dict):
            h_of_x = self.explicit_measurement_model(x)
            return meas_dict['meas1'] - h_of_x
        
        def explicit_measurement_model(self, x):
            z = 10. * x[0]
            return z

    # Measurement is velocity
    class dummy_MM_2_2(ImplicitMeasurementModel):
        def __init__(self) -> None:
            super().__init__(2, {'meas2': 1})
        
        def implicit_measurement_model(self, x, meas_dict):
            h_of_x = self.explicit_measurement_model(x)
            return meas_dict['meas2'] - h_of_x
        
        def explicit_measurement_model(self, x):
            z = 1. * x[1]
            return z

    class dummy_MMEKF_2(MIMEKF):
        def __init__(self):
            super().__init__(2)

        def motion_model(self, x, u):
            ret = torch.empty_like(x)
            pos = x[0]
            vel = x[1]
            vel_input = u[0]
            delta_t = u[1]
            ret[0] = pos + vel*delta_t
            ret[1] = vel + vel_input
            return ret

    test_MM_2_1 = dummy_MM_2_1().to(DEVICE)
    test_MM_2_2 = dummy_MM_2_2().to(DEVICE)
    test_E2 = dummy_MMEKF_2().to(DEVICE)

    us = torch.tensor([
        [1., 2., 1., 1., 1.],
        [0.5, 0.5, 0.5, 0.5, 0.5]
    ]).T.to(DEVICE)
    z1s = torch.tensor([1., 1.5, 2, 2.1, 2]).to(DEVICE)
    z2s = torch.tensor([0.1, 0.2, 0.5, 0.5, 0.5]).to(DEVICE)

    print('Multiple measurements state init')
    print(test_E2.state) 

    for u, z1, z2 in zip(us, z1s, z2s):
        test_E2.predict(u)
        test_E2.update_with_specific_meas({'meas1': z1}, test_MM_2_1)
        test_E2.update_with_specific_meas({'meas2': z2}, test_MM_2_2)

    print('Multiple measurements state final')
    print(test_E2.state) 

    print("END multiple measurements test with MIMEKF")
    print()

    ##############################

    ##############################
    # Try functional_call on one instance of the above example

    print("START functional_call test with MIMEKF")

    from torch.func import functional_call

    test_MM_3_1 = dummy_MM_2_1().to(DEVICE)
    test_MM_3_2 = dummy_MM_2_2().to(DEVICE)
    test_E3 = dummy_MMEKF_2().to(DEVICE)

    print('Multiple measurements state init')
    print(test_E3.state)

    test_E3_named_buffers_dict = dict(test_E3.named_buffers())

    for u, z1, z2 in zip(us, z1s, z2s):
        functional_call(test_E3, test_E3_named_buffers_dict, 
                        args=('predict'), kwargs={'u': u})
        functional_call(test_E3, test_E3_named_buffers_dict, 
                        args=('update_with_specific_meas', test_MM_3_1),
                        kwargs={'meas_dict': {'meas1': z1}})
        functional_call(test_E3, test_E3_named_buffers_dict, 
                        args=('update_with_specific_meas', test_MM_3_2),
                        kwargs={'meas_dict': {'meas2': z2}})

    # NOTE: as functional calls separate the state from the filter instance, this will be empty
    # So it needs to be updated with the latest state as stored in the external "buffers"
    # And strict=False because it should only restore persistent buffers
    test_E3.load_state_dict(test_E3_named_buffers_dict, strict=False)
    print('Multiple measurements state final')
    print(test_E3.state) 

    print("END functional_call test with MIMEKF")
    print()

    ##############################

    ##############################
    # Try vmap magic on multiple instances of the same example as above

    print("START vmap test with MIMEKF")

    from torch.func import vmap, stack_module_state

    NUM_INSTANCES = 100 * 100
    test_MM_4_1 = dummy_MM_2_1().to(DEVICE)
    test_MM_4_2 = dummy_MM_2_2().to(DEVICE)
    test_set_E4 = [dummy_MMEKF_2().to(DEVICE) for _ in range(NUM_INSTANCES)]


    print('Multiple measurements state init')
    print('First state: ', test_set_E4[0].state)

    # For without vmap
    # test_set_E4_named_buffers_dict_list = [dict(test_E4.named_buffers()) for test_E4 in test_set_E4]
    
    # For with vmap
    test_set_E4_named_params, test_set_E4_named_buffers  = stack_module_state(test_set_E4)

    def call_ekf_predict(buffers, kwargs):
        args_to_be_passed = ( 'predict' )
        # kwargs_to_be_passed = kwargs
        return functional_call(test_set_E4[0], buffers, args_to_be_passed, kwargs)
    
    def call_ekf_update_with_specific_meas(buffers, specific_meas_model, kwargs):
        args_to_be_passed = ( 'update_with_specific_meas', specific_meas_model )
        # kwargs_to_be_passed = kwargs
        return functional_call(test_set_E4[0], buffers, args_to_be_passed, kwargs)

    print('Starting the main computation')
    for u, z1, z2 in zip(us, z1s, z2s):
        # Without vmap
        # for jx in range(NUM_INSTANCES):
        #     call_ekf_predict(
        #         test_set_E4_named_buffers_dict_list[jx], {'u': torch.atleast_1d(u)})
        #     call_ekf_update_with_specific_meas(
        #         test_set_E4_named_buffers_dict_list[jx], test_MM_4_1, {'meas_dict': {'meas1': torch.atleast_1d(z1)}})
        #     call_ekf_update_with_specific_meas(
        #         test_set_E4_named_buffers_dict_list[jx], test_MM_4_2, {'meas_dict': {'meas2': torch.atleast_1d(z2)}})

        # With vmap
        # NOTE 1: Don't mention args and kwargs to vmap, just pass them as positional arguments
        # Otherwise, vmap assumes IT is receiving args and kwargs instead of the function vectorized over
        # NOTE 2 test_set_E4_named_buffers is a dict of tensors that have different keys
        # depending on the iteration. In the beginning as stack_module_state() is used here,
        # it returns ALL buffers of a module. But call_single_model returns only persistent buffers
        # which is all that is required anyway.
        # In practice, it would be better to build stacked buffers separately and maintain them
        # as vmapping will be done on only one instance of the model. But for this test, this is fine.
        test_set_E4_named_buffers = vmap(call_ekf_predict, in_dims=(0, None), out_dims=0)(
            test_set_E4_named_buffers, {'u': u})
        test_set_E4_named_buffers = vmap(call_ekf_update_with_specific_meas, in_dims=(0, None, None), out_dims=0)(
            test_set_E4_named_buffers, test_MM_4_1,
            {'meas_dict': {'meas1': z1}})
        test_set_E4_named_buffers = vmap(call_ekf_update_with_specific_meas, in_dims=(0, None, None), out_dims=0)(
            test_set_E4_named_buffers, test_MM_4_2,
            {'meas_dict': {'meas2': z2}})
    print('Done with the main computation')


    # Put stuff back into the respective filters
    
    # Without vmap
    # for test_E4, test_set_E4_named_buffers_dict in zip(test_set_E4, test_set_E4_named_buffers_dict_list):
    #     test_E4.load_state_dict(test_set_E4_named_buffers_dict, strict=False)

    # With vmap
    # This is indeed a dirty way to handle data parallelism because a lot of effort 
    # is spent in loading "back" data into the respective instances
    # But in truth that's not required. We can just use the first instance as the meta model
    # and maintain the data ALL the time in stacked buffers
    for ix in range(len(test_set_E4)):
        new_temp_state_dict = {}
        for k in test_set_E4_named_buffers.keys():
            new_temp_state_dict[k] = test_set_E4_named_buffers[k][ix]
        test_set_E4[ix].load_state_dict(new_temp_state_dict, strict=False)

    print('Multiple measurements state final')
    print('First state: ', test_set_E4[0].state)

    # All close test with others states
    for ix, test_E4 in enumerate(test_set_E4[1:]):
        assert torch.allclose(test_set_E4[0].state_mean, test_E4.state_mean), (
            f"Mismatch for {ix+1}th state mean\n"
            f"test_set_E4[0].state_mean = {test_set_E4[0].state_mean},"
            f"test_E4.state_mean[{ix+1}] = {test_E4.state_mean}")
        assert torch.allclose(test_set_E4[0].state_cov, test_E4.state_cov), (
            f"Mismatch for {ix+1}th state cov\n"
            f"test_set_E4[0].state_cov = {test_set_E4[0].state_cov},"
            f"test_E4.state_cov[{ix+1}] = {test_E4.state_cov}")
    print("Test for all other instances having same value passed")

    print("END vmap test with MIMEKF")
    print()
    ##############################

    ##############################
    # Try multiple measurements PER (for one) implicit measurement model

    print("START multiple measurements (per) test with MIMEKF")

    # This constraint has no physical meaning! Just for testing!
    class dummy_MM_5_1(ImplicitMeasurementModel):
        def __init__(self) -> None:
            super().__init__(2, {'meas1': 1, 'meas2': 1})
        
        def implicit_measurement_model(self, x, meas_dict):
            meas1 = meas_dict['meas1']
            meas2 = meas_dict['meas2']

            ret = torch.cat([
                meas1 - x[0],
                meas2 - x[1]/10.
            ])
            return ret
        
    test_MM_5_1 = dummy_MM_5_1().to(DEVICE)
    test_MM_5_2 = dummy_MM_2_2().to(DEVICE)
    test_E5 = dummy_MMEKF_2().to(DEVICE)

    print('Multiple measurements state init')
    print(test_E5.state)

    for u, z1, z2 in zip(us, z1s, z2s):
        test_E5.predict(u)
        test_E5.update_with_specific_meas(
            {'meas1': z1,
             'meas2': z2}, test_MM_5_1)
        test_E5.update_with_specific_meas(
            {'meas2': z2}, test_MM_5_2)

    print('Multiple measurements state final')
    print(test_E5.state)

    print("END multiple measurements (per) test with MIMEKF")
    ##############################

    ###########################################################
        