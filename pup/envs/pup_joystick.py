"""A joystick-controlled RL environment for the Pup quadruped."""

from typing import Any

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env

from pup.envs import rewards
from pup.envs.config import default_config
from pup.envs.constants import CONTACT_SENSORS, MJX_SCENE
from pup.envs.math_utils import get_sensor_data, quat_inv, rotate
from pup.jaxlab.ex3_quaternions import gravity_in_body_frame


class PupJoystick(mjx_env.MjxEnv):
    """Track commanded body velocities using 12 joint actions at 50 Hz."""

    def __init__(
        self,
        config=None,
        config_overrides: dict | None = None,
    ) -> None:
        """Load the robot, prepare MJX, and configure observations."""
        super().__init__(config or default_config(), config_overrides)

        # Load the MuJoCo model and prepare its MJX representation.
        self._mj_model = mujoco.MjModel.from_xml_path(str(MJX_SCENE))
        self._mj_model.opt.timestep = self._config.sim_dt
        self._mjx_model = mjx.put_model(
            self._mj_model,
            impl=self._config.impl,
        )

        # Store the standing pose and joint limits.
        self._default_pose = jnp.array(
            self._mj_model.keyframe("home").qpos[7:]
        )
        self._home = jnp.array(
            self._mj_model.keyframe("home").qpos
        )
        self._joint_limits = jnp.array(self._mj_model.jnt_range[1:])

        self._trunk_id = self._mj_model.body("trunk").id
        self._imu_id = self._mj_model.site("imu").id

        # Find each foot's contact reading in the sensor array.
        self._contact_addresses = jnp.array([
            self._mj_model.sensor(name).adr[0]
            for name in CONTACT_SENSORS
        ])

        # Match the noise amplitudes to the 45 observation entries.
        noise = self._config.noise_config
        self._noise_scale = jnp.concatenate([
            jnp.full(3, noise.gyro),
            jnp.full(3, noise.gravity),
            jnp.zeros(3),
            jnp.full(12, noise.joint_pos),
            jnp.full(12, noise.joint_vel),
            jnp.zeros(12),
        ])

    @property
    def xml_path(self) -> str:
        """Return the robot scene's absolute path."""
        return str(MJX_SCENE)

    @property
    def action_size(self) -> int:
        """Return the number of action values per robot."""
        return 12

    @property
    def mj_model(self) -> mujoco.MjModel:
        """Return the MuJoCo model used for metadata and rendering."""
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        """Return the MJX model used for physics calculations."""
        return self._mjx_model

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Start a new trial near the standing pose."""
        rng, pose_key, command_key = jax.random.split(rng, 3)

        # Slightly vary the starting joint angles.
        pose_noise = jax.random.uniform(
            pose_key,
            shape=(12,),
            minval=-1.0,
            maxval=1.0,
        )
        qpos = self._home.at[7:].add(
            self._config.reset_noise * pose_noise
        )

        data = mjx_env.make_data(
            self.mj_model,
            qpos=qpos,
            ctrl=self._default_pose,
            impl=self._config.impl,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )

        # Calculate quantities such as sensor readings at this pose.
        data = mjx.forward(self.mjx_model, data)

        info = dict(
            rng=rng,
            command=self.sample_command(command_key),
            step=jnp.int32(0),
            last_act=jnp.zeros(12),
            last_last_act=jnp.zeros(12),
            feet_air_time=jnp.zeros(4),
            last_contact=jnp.zeros(4, dtype=bool),
            fixed_command=jnp.bool_(False),
        )

        metrics = {
            name: jnp.zeros(())
            for name in self._config.reward_config.scales
        }

        obs = self._get_obs(data, info)

        return mjx_env.State(
            data,
            obs,
            jnp.zeros(()),
            jnp.zeros(()),
            metrics,
            info,
        )

    def _get_obs(
        self,
        data: mjx.Data,
        info: dict[str, Any],
    ) -> jax.Array:
        """Build the 45-value policy observation with sensor noise."""
        gyro = get_sensor_data(self.mj_model, data, "gyro")
        gravity = gravity_in_body_frame(data.qpos[3:7])

        obs = jnp.concatenate([
            gyro,
            gravity,
            info["command"],
            data.qpos[7:] - self._default_pose,
            data.qvel[6:],
            info["last_act"],
        ])

        # Advance the random key so later observations get fresh noise.
        rng, noise_key = jax.random.split(info["rng"])
        info["rng"] = rng

        noise = jax.random.uniform(
            noise_key,
            shape=obs.shape,
            minval=-1.0,
            maxval=1.0,
        )

        return (
            obs
            + noise
            * self._noise_scale
            * self._config.noise_config.level
        )

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        """Detect an overturned robot, low body, or invalid position."""
        upvector = get_sensor_data(self.mj_model, data, "upvector")

        upside_down = upvector[2] < 0.0
        too_low = data.qpos[2] < 0.12
        invalid_position = ~jnp.all(jnp.isfinite(data.qpos))

        return upside_down | too_low | invalid_position

    def sample_command(self, rng: jax.Array) -> jax.Array:
        """Sample a velocity command, with a 10% chance of standing."""
        velocity_key, standing_key = jax.random.split(rng)

        command = jax.random.uniform(
            velocity_key,
            shape=(3,),
            minval=jnp.array(self._config.command_config.minimum),
            maxval=jnp.array(self._config.command_config.maximum),
        )

        stand_still = jax.random.uniform(standing_key) < 0.1

        return jnp.where(
            stand_still,
            jnp.zeros_like(command),
            command,
        )

    def _update_feet(self, data: mjx.Data, info: dict) -> tuple:
        """Read foot contact and update time spent in the air."""
        contact = data.sensordata[self._contact_addresses] > 0

        first_contact = (
            (info["feet_air_time"] > 0)
            & (contact | info["last_contact"])
        )

        info = {
            **info,
            "feet_air_time": info["feet_air_time"] + self.dt,
        }

        return info, contact, first_contact

    def _maybe_resample_command(
        self,
        rng: jax.Array,
        info: dict,
        step: jax.Array,
    ) -> dict:
        """Periodically choose a new command unless it is fixed."""
        rng, key = jax.random.split(rng)

        resample = (
            step % self._config.command_config.resample_steps == 0
        )
        resample &= ~info["fixed_command"]

        return {
            **info,
            "rng": rng,
            "command": jnp.where(
                resample,
                self.sample_command(key),
                info["command"],
            ),
        }

    def _reward_terms(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict,
        done: jax.Array,
        first_contact: jax.Array,
    ) -> dict:
        """Calculate the individual, unscaled rewards and costs."""
        world_velocity = get_sensor_data(
            self.mj_model, data, "global_linvel"
        )
        local_velocity = rotate(
            world_velocity,
            quat_inv(data.qpos[3:7]),
        )
        angular_velocity = get_sensor_data(
            self.mj_model, data, "gyro"
        )

        return dict(
            tracking_lin_vel=rewards.reward_tracking_lin_vel(
                info["command"], local_velocity
            ),
            tracking_ang_vel=rewards.reward_tracking_ang_vel(
                info["command"], angular_velocity
            ),
            lin_vel_z=rewards.cost_lin_vel_z(world_velocity),
            ang_vel_xy=rewards.cost_ang_vel_xy(angular_velocity),
            orientation=rewards.cost_orientation(
                gravity_in_body_frame(data.qpos[3:7])
            ),
            torques=rewards.cost_torques(data.actuator_force),
            action_rate=rewards.cost_action_rate(
                action,
                info["last_act"],
                info["last_last_act"],
            ),
            feet_air_time=rewards.reward_feet_air_time(
                info["feet_air_time"],
                first_contact,
                info["command"],
            ),
            stand_still=rewards.cost_stand_still(
                info["command"],
                data.qpos[7:],
                self._default_pose,
            ),
            pose=jnp.exp(
                -rewards.cost_joint_pose_deviation(
                    data.qpos[7:],
                    self._default_pose,
                )
            ),
            termination=rewards.cost_termination(done),
        )

    def step(
        self,
        state: mjx_env.State,
        action: jax.Array,
    ) -> mjx_env.State:
        """Apply one action and advance the environment by 0.02 s."""
        info = dict(state.info)

        # Convert joint offsets into target joint angles.
        motor_targets = (
            self._default_pose
            + action * self._config.action_scale
        )

        # Advance five physics steps with these targets held fixed.
        data = mjx_env.step(
            self.mjx_model,
            state.data,
            motor_targets,
            self.n_substeps,
        )

        info, contact, first_contact = self._update_feet(data, info)
        done = self._get_termination(data)

        # Score the action using the previous action history.
        terms = self._reward_terms(
            data,
            action,
            info,
            done,
            first_contact,
        )

        scales = self._config.reward_config.scales
        scaled = {
            name: value * scales[name]
            for name, value in terms.items()
        }

        reward = jnp.clip(
            sum(scaled.values()) * self.dt,
            0.0,
            10000.0,
        )

        # Store this action after calculating its smoothness cost.
        info["last_last_act"] = info["last_act"]
        info["last_act"] = action

        # Preserve any metrics added by the training wrappers.
        metrics = {**state.metrics, **scaled}

        info.update(
            feet_air_time=info["feet_air_time"] * ~contact,
            last_contact=contact,
            step=info["step"] + 1,
        )

        info = self._maybe_resample_command(
            info["rng"],
            info,
            info["step"],
        )

        obs = self._get_obs(data, info)

        return state.replace(
            data=data,
            obs=obs,
            reward=reward,
            done=done.astype(jnp.float32),
            metrics=metrics,
            info=info,
        )