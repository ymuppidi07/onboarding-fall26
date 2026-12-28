"""A motor driver computes torque from position and velocity errors."""

import mujoco
import numpy as np


class PDController:
    """Joint proportional-derivative control with physical torque limits."""

    def __init__(
        self,
        kp: np.ndarray | float,
        kd: np.ndarray | float,
        torque_limit: float = 20.0,
    ) -> None:
        """Store gains and the torque limit."""
        self.kp = np.asarray(kp, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.torque_limit = torque_limit

    def __call__(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_des: np.ndarray,
        qd_des: np.ndarray | None = None,
    ) -> np.ndarray:
        """Calculate and limit the 12 joint torques."""
        if qd_des is None:
            qd_des = np.zeros_like(qd)

        position_error = q_des - q
        velocity_error = qd_des - qd

        torque = self.kp * position_error + self.kd * velocity_error

        return np.clip(torque, -self.torque_limit, self.torque_limit)


def joint_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[np.ndarray, np.ndarray]:
    """Return independent copies of the 12 joint angles and velocities."""
    q = data.qpos[7:].copy()
    qd = data.qvel[6:].copy()
    return q, qd