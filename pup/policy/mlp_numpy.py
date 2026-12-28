"""Run an exported Brax policy using NumPy."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def swish(x: np.ndarray) -> np.ndarray:
    """Apply the activation function used by the hidden layers."""
    return x / (1.0 + np.exp(-x))


class NumpyPolicy:
    """Load saved network parameters and calculate joint actions."""

    def __init__(self, archive: dict) -> None:
        """Read network layers, normalization values, and metadata."""
        self.obs_mean = np.asarray(archive["obs_mean"])
        self.obs_std = np.asarray(archive["obs_std"])

        self.n_layers = int(archive["n_layers"])
        self.obs_size = int(archive["obs_size"])
        self.action_size = int(archive["action_size"])

        self.action_scale = float(archive["action_scale"])
        self.default_pose = np.asarray(archive["default_pose"])

        self.hidden_activation = str(
            archive["hidden_activation"].item()
        )
        self.obs_layout = str(archive["obs_layout"].item())

        self.kernels = [
            np.asarray(archive[f"kernel_{index}"])
            for index in range(self.n_layers)
        ]

        self.biases = [
            np.asarray(archive[f"bias_{index}"])
            for index in range(self.n_layers)
        ]

    @classmethod
    def load(cls, path: str | Path) -> "NumpyPolicy":
        """Load an exported policy from an .npz file."""
        with np.load(Path(path), allow_pickle=False) as archive:
            arrays = {
                key: archive[key]
                for key in archive.files
            }

        return cls(arrays)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Convert one observation into 12 actions."""
        obs = np.asarray(obs)

        if obs.shape != (self.obs_size,):
            raise ValueError(
                f"Expected observation shape ({self.obs_size},), "
                f"received {obs.shape}."
            )

        # Rescale observations using the training statistics.
        x = (obs - self.obs_mean) / self.obs_std

        # Pass through each hidden layer.
        for index in range(self.n_layers - 1):
            x = swish(
                x @ self.kernels[index] + self.biases[index]
            )

        # Calculate the final layer without a hidden activation.
        logits = (
            x @ self.kernels[-1] + self.biases[-1]
        )

        # Use the action means for deterministic control.
        return np.tanh(logits[:self.action_size])

    def joint_targets(self, obs: np.ndarray) -> np.ndarray:
        """Convert actions into target joint angles in radians."""
        action = self(obs)

        return self.default_pose + self.action_scale * action