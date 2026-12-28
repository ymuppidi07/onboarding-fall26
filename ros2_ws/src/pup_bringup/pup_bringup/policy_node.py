"""Run the exported Pup policy as a ROS 2 node."""

from __future__ import annotations

import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import Imu, JointState

from pup.envs.constants import CHECKPOINTS, DEFAULT_POSE, JOINT_NAMES, OBS_LAYOUT
from pup.policy import NumpyPolicy, gravity_in_body_frame, quat_wxyz_from_xyzw
from pup_interfaces.msg import JointCommand

CONTROL_PERIOD_S = 0.02
OBS_SIZE = 45

DEFAULT_POLICY_PATH = str(
    CHECKPOINTS / "pup_joystick_flat_reference.npz"
)


class PolicyNode(Node):
    """Receive sensors, run the policy, and publish joint targets."""

    def __init__(self) -> None:
        """Load the policy and configure ROS communication."""
        super().__init__("pup_policy")

        self.declare_parameter("policy_path", DEFAULT_POLICY_PATH)
        self.declare_parameter("kp", 25.0)
        self.declare_parameter("kd", 0.5)

        policy_path = str(self.get_parameter("policy_path").value)
        self.policy = NumpyPolicy.load(policy_path)

        if self.policy.obs_size != OBS_SIZE:
            raise ValueError(
                f"Expected a policy with {OBS_SIZE} observation values, "
                f"received {self.policy.obs_size}."
            )

        self.kp = float(self.get_parameter("kp").value)
        self.kd = float(self.get_parameter("kd").value)
        self.default_pose = np.asarray(DEFAULT_POSE, dtype=float)

        # Latest sensor messages and movement request.
        self.joint_state: JointState | None = None
        self.imu: Imu | None = None
        self.command = np.zeros(3)

        # History used by the observation and control-rate logging.
        self.last_action = np.zeros(12)
        self.publish_count = 0

        sensor_qos = QoSPresetProfiles.SENSOR_DATA.value

        self.create_subscription(
            JointState,
            "/pup/joint_states",
            self._on_joint_state,
            sensor_qos,
        )
        self.create_subscription(
            Imu,
            "/pup/imu",
            self._on_imu,
            sensor_qos,
        )
        self.create_subscription(
            Twist,
            "/cmd_vel",
            self._on_cmd_vel,
            10,
        )

        self.publisher = self.create_publisher(
            JointCommand,
            "/pup/joint_command",
            10,
        )

        self.create_timer(CONTROL_PERIOD_S, self._on_timer)
        self.create_timer(1.0, self._log_rate)

        self.get_logger().info(
            f"loaded {policy_path}; observation layout: {OBS_LAYOUT}"
        )

    def _on_joint_state(self, message: JointState) -> None:
        """Store the latest joint angles and velocities."""
        self.joint_state = message

    def _on_imu(self, message: Imu) -> None:
        """Store the latest orientation and angular velocity."""
        self.imu = message

    def _on_cmd_vel(self, message: Twist) -> None:
        """Store requested forward, sideways, and turning speeds."""
        self.command = np.array([
            message.linear.x,
            message.linear.y,
            message.angular.z,
        ])

    def _ordered_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Arrange joint measurements in the policy's joint order."""
        index = {
            name: position
            for position, name in enumerate(self.joint_state.name)
        }
        order = [index[name] for name in JOINT_NAMES]

        q = np.asarray(
            self.joint_state.position,
            dtype=float,
        )[order]

        qd = np.asarray(
            self.joint_state.velocity,
            dtype=float,
        )[order]

        return q, qd

    def _build_observation(self) -> np.ndarray:
        """Build the same 45-value observation used during training."""
        q, qd = self._ordered_joint_state()

        gyro = np.array([
            self.imu.angular_velocity.x,
            self.imu.angular_velocity.y,
            self.imu.angular_velocity.z,
        ])

        orientation = self.imu.orientation

        quaternion = quat_wxyz_from_xyzw([
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        ])

        gravity = gravity_in_body_frame(quaternion)

        return np.concatenate([
            gyro,
            gravity,
            self.command,
            q - self.default_pose,
            qd,
            self.last_action,
        ])

    def _on_timer(self) -> None:
        """Calculate and publish one set of joint targets."""
        if self.joint_state is None or self.imu is None:
            return

        obs = self._build_observation()
        action = self.policy(obs)

        targets = (
            self.default_pose
            + self.policy.action_scale * action
        )

        message = JointCommand()
        message.header.stamp = self.get_clock().now().to_msg()
        message.position = targets.tolist()
        message.kp = np.full(12, self.kp).tolist()
        message.kd = np.full(12, self.kd).tolist()

        self.publisher.publish(message)

        self.last_action = action.copy()
        self.publish_count += 1

    def _log_rate(self) -> None:
        """Report the approximate command rate once a second."""
        if self.joint_state is None or self.imu is None:
            self.get_logger().warn(
                "waiting for /pup/joint_states and /pup/imu ..."
            )
            return

        self.get_logger().info(
            f"{self.publish_count} Hz | "
            f"command={np.round(self.command, 2).tolist()}"
        )
        self.publish_count = 0


def main(argv: list[str] | None = None) -> None:
    """Start the node and process ROS messages until shutdown."""
    rclpy.init(args=argv if argv is not None else sys.argv)
    node = PolicyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()