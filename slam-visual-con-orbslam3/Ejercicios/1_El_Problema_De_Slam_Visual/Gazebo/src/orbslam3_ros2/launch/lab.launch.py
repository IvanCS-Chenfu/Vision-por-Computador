import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("orbslam3_ros2")
    world = os.path.join(share, "worlds", "casa_orbslam3.sdf")
    models = os.path.join(share, "models")
    bridge = os.path.join(share, "config", "bridge.yaml")
    slam_launch = os.path.join(share, "launch", "orbslam3.launch.py")
    gui = LaunchConfiguration("gui")
    gazebo_gui = LaunchConfiguration("gazebo_gui")
    rviz = LaunchConfiguration("rviz")
    mode = LaunchConfiguration("mode")
    auto_mission = LaunchConfiguration("auto_mission")

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="mono"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("gazebo_gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("auto_mission", default_value="false"),
        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            models + os.pathsep + os.environ.get("GZ_SIM_RESOURCE_PATH", "")),
        ExecuteProcess(
            cmd=["gz", "sim", "-r", world],
            output="screen",
            additional_env={"GZ_SIM_RESOURCE_PATH": models},
            condition=IfCondition(gazebo_gui),
        ),
        ExecuteProcess(
            cmd=["gz", "sim", "-s", "-r", world],
            output="screen",
            additional_env={"GZ_SIM_RESOURCE_PATH": models},
            condition=UnlessCondition(gazebo_gui),
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="gazebo_ros_bridge",
            output="screen",
            parameters=[{"config_file": bridge}],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch),
            launch_arguments={"mode": mode, "viewer": gui}.items(),
        ),
        Node(
            package="orbslam3_ros2",
            executable="ground_truth_adapter",
            name="ground_truth_adapter",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
        Node(
            package="orbslam3_ros2",
            executable="trajectory_force_controller",
            name="trajectory_force_controller",
            output="screen",
            parameters=[{"use_sim_time": True, "auto_mission": auto_mission}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", os.path.join(share, "rviz", "orbslam3.rviz")],
            condition=IfCondition(rviz),
        ),
    ])
