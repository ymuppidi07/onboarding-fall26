"""Calculate individual rewards and costs for Pup's movement."""

import jax
import jax.numpy as jnp


def reward_tracking_lin_vel(
    command: jax.Array,
    local_linvel: jax.Array,
    sigma: float = 0.25,
) -> jax.Array:
    """Reward matching commanded forward and sideways speeds."""
    error = command[:2] - local_linvel[:2]
    squared_error = jnp.sum(error ** 2)

    return jnp.exp(-squared_error / sigma)


def reward_tracking_ang_vel(
    command: jax.Array,
    ang_vel: jax.Array,
    sigma: float = 0.25,
) -> jax.Array:
    """Reward matching the commanded turning rate."""
    error = command[2] - ang_vel[2]

    return jnp.exp(-(error ** 2) / sigma)


def cost_action_rate(
    act: jax.Array,
    last_act: jax.Array,
    last_last_act: jax.Array,
) -> jax.Array:
    """Penalize abrupt changes in joint actions."""
    action_change = act - last_act
    change_in_action_change = (
        act - 2.0 * last_act + last_last_act
    )

    return (
        jnp.sum(action_change ** 2)
        + jnp.sum(change_in_action_change ** 2)
    )


def cost_lin_vel_z(velocity: jax.Array) -> jax.Array:
    """Measure vertical body motion."""
    return velocity[2] ** 2


def cost_ang_vel_xy(velocity: jax.Array) -> jax.Array:
    """Measure rolling and pitching motion."""
    return jnp.sum(velocity[:2] ** 2)


def cost_orientation(gravity: jax.Array) -> jax.Array:
    """Measure body tilt using the gravity direction."""
    return jnp.sum(gravity[:2] ** 2)


def cost_torques(torques: jax.Array) -> jax.Array:
    """Measure the size of the motor torques."""
    return jnp.sum(torques ** 2)


# Each leg has three joints.
# Knee displacement receives a smaller penalty than hip displacement.
POSE_WEIGHTS = jnp.array([1.0, 1.0, 0.1] * 4)


def cost_joint_pose_deviation(
    q: jax.Array,
    default_pose: jax.Array,
) -> jax.Array:
    """Measure weighted joint displacement from the default pose."""
    return jnp.sum(
        jnp.square(q - default_pose) * POSE_WEIGHTS
    )


def cost_stand_still(
    command: jax.Array,
    q: jax.Array,
    default_pose: jax.Array,
) -> jax.Array:
    """Measure pose displacement when the command is near zero."""
    pose_difference = jnp.sum(jnp.abs(q - default_pose))
    standing_command = jnp.linalg.norm(command) < 0.01

    return pose_difference * standing_command


def cost_termination(done: jax.Array) -> jax.Array:
    """Return a cost of one when termination occurs."""
    return done.astype(jnp.float32)


def reward_feet_air_time(
    air_time: jax.Array,
    first_contact: jax.Array,
    command: jax.Array,
) -> jax.Array:
    """Score foot swing durations when moving is commanded."""
    swing_score = jnp.sum(
        (air_time - 0.1) * first_contact
    )
    moving_command = jnp.linalg.norm(command) > 0.01

    return swing_score * moving_command