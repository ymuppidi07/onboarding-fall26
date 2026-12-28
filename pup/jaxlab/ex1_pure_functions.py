"""Practice calculations that JAX can trace and compile."""

import jax
import jax.numpy as jnp


def absolute_value(x: jax.Array) -> jax.Array:
    """Return the absolute value of each element."""
    return jnp.where(x >= 0, x, -x)


def replace_element(
    values: jax.Array,
    index: jax.Array,
    value: jax.Array,
) -> jax.Array:
    """Return an updated array with one element replaced."""
    return values.at[index].set(value)


def sum_indices(count: jax.Array) -> jax.Array:
    """Sum the integers from zero through count minus one."""
    count = jnp.asarray(count)

    def add_index(index, total):
        return total + index

    initial_total = jnp.zeros((), dtype=count.dtype)

    return jax.lax.fori_loop(
        0,
        count,
        add_index,
        initial_total,
    )