# Author: Aravind Battaje <battaje@tu-berlin.de>

from abc import ABC, abstractmethod

import torch
from torch.nn import Module
from torch.autograd.functional import jacobian

class EKF(ABC, Module):
    """
    Abstract class for an extended Kalman filter.

    Notation as in Thrun et al., Probabilistic Robotics
    """

    def __init__(self, state_dim, meas_dim, 
                 dtype=torch.float64,
                 outlier_rejection_enabled=True,
                 outlier_threshold=1.0):
        super().__init__()

        self._state_dim = state_dim
        self._meas_dim = meas_dim
        self.dtype = dtype
        self.outlier_rejection_enabled = outlier_rejection_enabled
        self.outlier_distance_threshold = outlier_threshold

        self.register_buffer('state_mean', torch.zeros(self._state_dim, dtype=dtype))
        self.register_buffer('state_cov', torch.eye(self._state_dim, dtype=dtype))

        self.set_motion_noise_static()
        self.set_measurement_noise_static()


    @property
    def state_dim(self):
        return self._state_dim

    @property
    def meas_dim(self):
        return self._meas_dim

    @abstractmethod
    def motion_model(self, x, u):
        raise NotImplementedError

    def motion_model_jac(self, x, u):
        """Autograd jacobian w.r.t state.

        Override to implement own jacobian"""
        return jacobian(self.motion_model, (x, u))[0]

    def set_motion_noise_static(self):
        self._R = torch.eye(self._state_dim, dtype=self.dtype)

    def predict(self, u, custom_motion_noise=None):
        self.state_mean = self.motion_model(self.state_mean, u)
        G_t = self.motion_model_jac(self.state_mean, u)

        if G_t.ndim == 1:
            G_t = G_t.unsqueeze(0)
        
        motion_noise = self._R if custom_motion_noise is None else custom_motion_noise
        self.state_cov = torch.matmul(G_t, torch.matmul(self.state_cov, G_t.t())) + motion_noise

        # TODO: Enable partial inputs

    @abstractmethod
    def measurement_model(self, x):
        raise NotImplementedError

    def measurement_model_jac(self, x):
        """Override to implement own jacobian"""
        return jacobian(self.measurement_model, x)

    def set_measurement_noise_static(self):
        self._Q = torch.eye(self._meas_dim, dtype=self.dtype)

    def update(self, z, custom_measurement_noise=None):
        H_t = self.measurement_model_jac(self.state_mean)

        if H_t.ndim == 1:
            H_t = H_t.unsqueeze(0)
        
        K_part_1 = torch.matmul(self.state_cov, H_t.t())
        measurement_noise = self._Q if custom_measurement_noise is None else custom_measurement_noise
        K_part_1_2 = torch.matmul(H_t, K_part_1)
        K_part_2 = K_part_1_2 + measurement_noise

        try:
            K_part_2_inv = torch.inverse(K_part_2)
        except RuntimeError as e:
            # TODO convert this to log() instead of print()            
            print(f"WARN: Kalman update was not possible as {e}. Filter should (normally) recover soon.")
            # HACK resetting covariances. Maybe a more systematic approach is warranted
            self.set_state(torch.zeros_like(self.state[0]))
            return

        kalman_gain = torch.matmul(K_part_1, K_part_2_inv)
        innovation = z - self.measurement_model(self.state_mean)
        # print(f'innovation = {innovation}')

        if innovation.ndim == 0:
            innovation = innovation.unsqueeze(0)

        if self.outlier_rejection_enabled:
            innovation_distance = torch.sqrt(
                torch.matmul(innovation, torch.matmul(K_part_2_inv, innovation.t())))
            # print(f'innovation distance = {innovation_distance}')

            # Don't update if outlier detected
            if innovation_distance > self.outlier_distance_threshold:
                return

        self.state_mean = self.state_mean + torch.matmul(kalman_gain, innovation)
        self.state_cov = self.state_cov - torch.matmul(torch.matmul(kalman_gain, H_t), self.state_cov)

        # TODO: Enable partial update

    def forward(self, u, z, custom_motion_noise=None, custom_measurement_noise=None):
        self.predict(u, custom_motion_noise)
        self.update(z, custom_measurement_noise)

        return self.state

    @property
    def state(self):
        return self.state_mean, self.state_cov

    def set_state(self, mean, cov=None):
        self.state_mean = mean
        self.state_cov = torch.eye(self._state_dim, dtype=self.dtype) if cov is None else cov


if __name__ == "__main__":

    ################
    # Example usages

    # Nonlinear motion and measurement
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

    # 1-D position and vel, with delta_t as addtional input
    class dummy_EKF_2(EKF):
        def __init__(self):
            super().__init__(2, 1)

        def motion_model(self, x, u):
            ret = torch.empty_like(x)
            pos = x[0]
            vel = x[1]
            vel_input = u[0]
            delta_t = u[1]
            ret[0] = pos + vel*delta_t
            ret[1] = vel + vel_input
            return ret

        def measurement_model(self, x):
            z = 10. * x[0]
            return z


    foo = dummy_EKF_2()

    us = torch.tensor([
        [1., 2., 1., 1., 1.],
        [0.5, 0.5, 0.5, 0.5, 0.5]
    ]).T
    zs = torch.tensor([1., 1.5, 2, 2.1, 2])

    print('dummy_EKF_2 init', foo.state) 

    for u, z in zip(us, zs):
        foo(u, z)

    print('dummy_EKF_2 final', foo.state) 


    ###################
    # Example of a "process" for simulation
    # that derives from the Bayes filter
    class dummy_Process(dummy_EKF_2):
        def __init__(self):
            super().__init__()
            self.x = torch.tensor([0., 0.])
            self.z = torch.tensor(0.)

        def step(self, u):
            # Note, you can add additive noise 
            # from the model using e.g., self._R,
            # or external too
            self.x = self.motion_model(self.x, u)
            self.z = self.measurement_model(self.x)

            return self.z

    bar = dummy_Process()
    print('dummy_Process trajectory:')
    for u in us:
        print(bar.step(u))
        