import jax
import jax.numpy as jnp


def pd_torques(
    q: jax.Array,
    qd: jax.Array,
    q_des: jax.Array,
    kp: float = 25.0,
    kd: float = 0.5,
) -> jax.Array:
    """Calculate the 12 joint torques for one robot."""
    position_error = q_des - q
    torque = kp * position_error - kd * qd

    return jnp.clip(torque, -20.0, 20.0)


def batched_pd(
    q: jax.Array,
    qd: jax.Array,
    q_des: jax.Array,
    kp: float = 25.0,
    kd: float = 0.5,
) -> jax.Array:
    """Calculate joint torques for N robots using shared gains."""
    controller_for_batch = jax.vmap(
        pd_torques,
        in_axes=(0, 0, 0, None, None),
    )

    return controller_for_batch(q, qd, q_des, kp, kd)