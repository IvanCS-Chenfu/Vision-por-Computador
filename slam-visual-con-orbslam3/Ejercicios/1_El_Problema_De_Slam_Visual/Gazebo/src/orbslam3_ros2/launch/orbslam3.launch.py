import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def make_node(context):
    mode = LaunchConfiguration("mode").perform(context)
    common_root = os.environ.get("ORB_SLAM3_ROOT")
    if not common_root:
        raise RuntimeError("Source Ejercicios/Comun/activar.sh antes de lanzar ORB-SLAM3")

    # El laboratorio usa una cámara monocular independiente y otra RGB-D.
    # Conservamos argumentos ROS para poder conectar otros sensores externos.
    left_topic = LaunchConfiguration("left_topic").perform(context)
    depth_topic = LaunchConfiguration("depth_topic").perform(context)
    if mode in ("mono", "mono_imu"):
        left_topic = "/camera/mono/image_raw"
    elif mode in ("rgbd", "rgbd_imu"):
        left_topic = "/camera/rgbd/image"
        depth_topic = "/camera/rgbd/depth_image"

    return [Node(
        package="orbslam3_ros2",
        executable="orbslam3_node",
        name="orbslam3",
        output="screen",
        parameters=[{
            "mode": mode,
            "vocabulary": os.path.join(common_root, "Vocabulary", "ORBvoc.txt"),
            "settings": os.path.join(
                get_package_share_directory("orbslam3_ros2"), "config", f"{mode}.yaml"),
            "viewer": ParameterValue(LaunchConfiguration("viewer"), value_type=bool),
            "left_topic": left_topic,
            "right_topic": LaunchConfiguration("right_topic"),
            "depth_topic": depth_topic,
            "imu_topic": LaunchConfiguration("imu_topic"),
            "map_frame": "orbslam3_map",
            "trajectory_file": LaunchConfiguration("trajectory_file"),
        }],
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="mono"),
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("left_topic", default_value="/camera/left/image_raw"),
        DeclareLaunchArgument("right_topic", default_value="/camera/right/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_raw"),
        DeclareLaunchArgument("imu_topic", default_value="/camera/imu"),
        DeclareLaunchArgument("trajectory_file", default_value="KeyFrameTrajectory.txt"),
        OpaqueFunction(function=make_node),
    ])
