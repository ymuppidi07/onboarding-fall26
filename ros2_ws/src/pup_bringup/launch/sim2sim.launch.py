"""Launch Pup's simulator, policy node, and optional keyboard control."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from pup.envs.constants import REPO_ROOT


def generate_launch_description() -> LaunchDescription:
    """Configure and start the sim2sim nodes."""
    headless = LaunchConfiguration("headless")
    policy_path = LaunchConfiguration("policy_path")
    teleop = LaunchConfiguration("teleop")
    realtime_factor = LaunchConfiguration("realtime_factor")

    default_policy = str(
        REPO_ROOT / "results" / "pup_policy.npz"
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "headless",
            default_value="true",
            description="Run without the simulator viewer window",
        ),
        DeclareLaunchArgument(
            "policy_path",
            default_value=default_policy,
            description="Path to the exported NumPy policy",
        ),
        DeclareLaunchArgument(
            "teleop",
            default_value="false",
            description="Start the optional keyboard control node",
        ),
        DeclareLaunchArgument(
            "realtime_factor",
            default_value="1.0",
            description="Requested simulation speed relative to real time",
        ),
        Node(
            package="pup_sim",
            executable="sim_node",
            name="pup_sim",
            output="screen",
            parameters=[{
                "headless": ParameterValue(
                    headless,
                    value_type=bool,
                ),
                "realtime_factor": ParameterValue(
                    realtime_factor,
                    value_type=float,
                ),
            }],
        ),
        Node(
            package="pup_bringup",
            executable="policy_node",
            name="pup_policy",
            output="screen",
            parameters=[{
                "policy_path": ParameterValue(
                    policy_path,
                    value_type=str,
                ),
            }],
        ),
        Node(
            package="pup_sim",
            executable="teleop_node",
            name="pup_teleop",
            output="screen",
            condition=IfCondition(teleop),
        ),
    ])