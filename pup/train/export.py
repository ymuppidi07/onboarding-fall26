"""Export a trained Brax policy as a NumPy-readable .npz file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from pup.envs.constants import ACTION_SCALE, DEFAULT_POSE, OBS_LAYOUT


def _layer_index(name: str) -> int:
    """Extract the number from a layer name such as hidden_3."""
    return int(name.rsplit("_", 1)[1])


def export_policy(
    params: Any,
    normalizer_params: Any,
    out_path: str | Path,
) -> Path:
    """Save policy layers, observation statistics, and metadata."""
    output = Path(out_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    # Get the network layers and put them in calculation order.
    layers = params["params"]
    layer_names = sorted(layers, key=_layer_index)

    obs_mean = np.asarray(normalizer_params.mean)
    obs_std = np.asarray(normalizer_params.std)

    # The final layer describes two values per joint action.
    final_bias = np.asarray(layers[layer_names[-1]]["bias"])
    action_size = final_bias.shape[0] // 2

    archive = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "n_layers": np.array(len(layer_names), dtype=np.int32),
        "obs_size": np.array(obs_mean.shape[0], dtype=np.int32),
        "action_size": np.array(action_size, dtype=np.int32),
        "action_scale": np.array(ACTION_SCALE),
        "default_pose": np.asarray(DEFAULT_POSE),
        "hidden_activation": np.array("swish"),
        "obs_layout": np.array(OBS_LAYOUT),
    }

    # Convert each layer's weights and biases to NumPy arrays.
    for index, name in enumerate(layer_names):
        archive[f"kernel_{index}"] = np.asarray(
            layers[name]["kernel"]
        )
        archive[f"bias_{index}"] = np.asarray(
            layers[name]["bias"]
        )

    # Use a file handle so the exact requested path is written.
    with output.open("wb") as stream:
        np.savez(stream, **archive)

    return output


def load_brax_params(checkpoint: str | Path) -> tuple:
    """Load observation statistics and policy parameters."""
    path = Path(checkpoint).resolve()

    if path.is_dir():
        from brax.training.agents.ppo import checkpoint as ppo_checkpoint

        params = ppo_checkpoint.load(path)
    else:
        from brax.io import model as model_io

        params = model_io.load_params(str(path))

    return params[0], params[1]


def main() -> None:
    """Read the checkpoint and output paths from the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to policy.pkl or an Orbax checkpoint directory",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination .npz file",
    )

    args = parser.parse_args()

    normalizer_params, policy_params = load_brax_params(
        args.checkpoint
    )

    output = export_policy(
        policy_params,
        normalizer_params,
        args.out,
    )

    print("wrote", output)


if __name__ == "__main__":
    main()