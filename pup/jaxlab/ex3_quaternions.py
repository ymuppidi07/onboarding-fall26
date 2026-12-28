"""Rotate vectors and express gravity relative to the robot's body."""

import jax
import jax.numpy as jnp


def quat_rotate(q: jax.Array, v: jax.Array) -> jax.Array:
    """Rotate a vector using a unit quaternion in wxyz order."""
    w = q[0]
    xyz = q[1:]

    temporary = 2.0 * jnp.cross(xyz, v)

    return v + w * temporary + jnp.cross(xyz, temporary)


def quat_inv(q: jax.Array) -> jax.Array:
    """Reverse the rotation represented by a unit quaternion."""
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def gravity_in_body_frame(q_wb: jax.Array) -> jax.Array:
    """Express the world's down direction in body coordinates."""
    world_down = jnp.array([0.0, 0.0, -1.0], dtype=q_wb.dtype)

    return quat_rotate(quat_inv(q_wb), world_down)