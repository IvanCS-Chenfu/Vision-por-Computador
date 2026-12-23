#!/usr/bin/env python3
import json
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from ros_gz_interfaces.srv import SetEntityPose


class TrajectoryController(Node):
    def __init__(self):
        super().__init__("orbslam3_lab_trajectory")
        raw = self.declare_parameter(
            "waypoints",
            "[[-10,-10,1,1.57079632679],[8.5,-10,1,1.57079632679]]",
        ).value
        self.waypoints = json.loads(raw)
        if len(self.waypoints) < 2:
            raise ValueError("La ruta necesita al menos dos waypoints")
        self.segment_index = 1
        self.segment_duration = float(self.declare_parameter("segment_duration", 18.5).value)
        if self.segment_duration <= 0.0:
            raise ValueError("segment_duration debe ser positiva")
        self.segment_started = time.monotonic()
        self.current_pose = list(map(float, self.waypoints[0]))
        self.segment_start_pose = self.current_pose.copy()
        self.busy = False
        self.client = self.create_client(SetEntityPose, "/world/casa_orbslam3/set_pose")
        self.timer = self.create_timer(0.1, self.advance)
        self.get_logger().info("Ruta de referencia lista; esperando el servicio set_pose de Gazebo")

    def advance(self):
        if self.busy or self.segment_index >= len(self.waypoints) or not self.client.service_is_ready():
            return
        target = list(map(float, self.waypoints[self.segment_index]))
        progress = min((time.monotonic() - self.segment_started) / self.segment_duration, 1.0)
        start = self.segment_start_pose
        yaw_delta = math.atan2(math.sin(target[3] - start[3]), math.cos(target[3] - start[3]))
        pose = [start[i] + progress * (target[i] - start[i]) for i in range(3)]
        pose.append(start[3] + progress * yaw_delta)

        request = SetEntityPose.Request()
        request.entity.name = "orbslam3_drone"
        request.entity.type = 2  # ros_gz_interfaces/msg/Entity.MODEL
        request.pose = Pose()
        request.pose.position.x = pose[0]
        request.pose.position.y = pose[1]
        request.pose.position.z = pose[2]
        request.pose.orientation.z = math.sin(pose[3] / 2.0)
        request.pose.orientation.w = math.cos(pose[3] / 2.0)
        self.busy = True
        future = self.client.call_async(request)
        future.add_done_callback(lambda result: self.completed(result, pose, target, progress))

    def completed(self, future, pose, target, progress):
        self.busy = False
        try:
            result = future.result()
            if result.success:
                self.current_pose = pose
                if progress >= 1.0:
                    self.segment_start_pose = target
                    self.segment_index += 1
                    if self.segment_index >= len(self.waypoints):
                        self.timer.cancel()
                        self.get_logger().info(
                            f"Trayectoria terminada en ({target[0]:.2f}, {target[1]:.2f}, "
                            f"{target[2]:.2f}), yaw={math.degrees(target[3]):.1f}°"
                        )
                    else:
                        self.segment_started = time.monotonic()
            else:
                self.get_logger().warning("Gazebo rechazó la pose solicitada")
        except Exception as error:  # noqa: BLE001
            self.get_logger().error(f"No se pudo mover el dron: {error}")


def main():
    rclpy.init()
    node = TrajectoryController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.timer.cancel()
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
