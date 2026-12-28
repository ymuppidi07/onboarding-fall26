"""Raise Pup smoothly from crouch before asking it to walk."""

import time
from contextlib import nullcontext

import mujoco
import numpy as np

from pup.sim.pd import PDController, joint_state
from pup.sim.viewer import load_scene, reset_to_keyframe


def stand_up(
    duration_s: float = 3.0,
    headless: bool = True,
    kp: float = 40.0,
    kd: float = 1.0,
) -> dict:
    """Move from crouch to home and return stability measurements."""
    model, data = load_scene()
    reset_to_keyframe(model, data, "crouch")

    crouch = model.keyframe("crouch").qpos[7:].copy()
    home = model.keyframe("home").qpos[7:].copy()
    controller = PDController(kp, kd)

    max_roll = 0.0
    max_pitch = 0.0
    fell = False

    if headless:
        context = nullcontext(None)
    else:
        from mujoco.viewer import launch_passive

        context = launch_passive(model, data)

    with context as viewer:
        while data.time < duration_s:
            if viewer is not None and not viewer.is_running():
                break

            started = time.perf_counter()

            # Move the target from crouch to home over one second.
            fraction = np.clip(data.time / 1.0, 0.0, 1.0)
            q_des = crouch + fraction * (home - crouch)

            # Read the joints, calculate torque, and advance physics.
            q, qd = joint_state(model, data)
            data.ctrl[:] = controller(q, qd, q_des)
            mujoco.mj_step(model, data)

            if not (
                np.all(np.isfinite(data.qpos))
                and np.all(np.isfinite(data.qvel))
            ):
                fell = True
                break

            # Measure body tilt from its orientation quaternion.
            w, x, y, z = data.qpos[3:7]
            roll = np.arctan2(
                2 * (w * x + y * z),
                1 - 2 * (x * x + y * y),
            )
            pitch = np.arcsin(
                np.clip(2 * (w * y - z * x), -1.0, 1.0)
            )

            max_roll = max(max_roll, float(abs(roll)))
            max_pitch = max(max_pitch, float(abs(pitch)))

            if data.qpos[2] < 0.12:
                fell = True

            if viewer is not None:
                viewer.sync()
                elapsed = time.perf_counter() - started
                time.sleep(max(0.0, model.opt.timestep - elapsed))

    return {
        "final_height": float(data.qpos[2]),
        "max_roll": max_roll,
        "max_pitch": max_pitch,
        "fell": fell,
    }