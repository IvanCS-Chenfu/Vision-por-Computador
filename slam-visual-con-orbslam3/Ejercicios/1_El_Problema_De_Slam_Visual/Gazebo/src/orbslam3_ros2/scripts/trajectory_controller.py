#!/usr/bin/env python3
"""Traza una Pol3 hacia los puntos seleccionados en RViz y pilota por velocidad."""

import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool


def clamp_vector(x: float, y: float, z: float, limit: float) -> tuple[float, float, float]:
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= limit or norm == 0.0:
        return x, y, z
    scale = limit / norm
    return x * scale, y * scale, z * scale


class TrajectoryController(Node):
    """Genera una referencia cúbica y la convierte en velocidad corporal."""

    def __init__(self) -> None:
        super().__init__("orbslam3_lab_trajectory")
        self.world_frame = str(self.declare_parameter("world_frame", "casa_orbslam3").value)
        self.max_speed = float(self.declare_parameter("max_speed", 1.0).value)
        self.position_gain = float(self.declare_parameter("position_gain", 1.2).value)
        self.max_yaw_rate = float(self.declare_parameter("max_yaw_rate", 0.5).value)
        self.position_tolerance = float(self.declare_parameter("position_tolerance", 0.12).value)
        self.velocity_tolerance = float(self.declare_parameter("velocity_tolerance", 0.12).value)
        self.state_timeout = float(self.declare_parameter("state_timeout", 0.5).value)

        self.odom = None
        self.odom_received_at = 0.0
        self.start = None
        self.target = None
        self.start_time = 0.0
        self.duration = 0.0
        self.start_yaw = 0.0
        self.reached_since = None

        self.create_subscription(Odometry, "/orbslam3_drone/odometry", self.on_odometry, 10)
        self.create_subscription(PointStamped, "/clicked_point", self.on_clicked_point, 10)
        self.twist_pub = self.create_publisher(Twist, "/orbslam3_drone/gazebo/command/twist", 10)
        self.enable_pub = self.create_publisher(Bool, "/orbslam3_drone/enable", 10)
        self.path_pub = self.create_publisher(Path, "/drone/commanded_path", 10)
        self.timer = self.create_timer(0.02, self.control_tick)
        self.get_logger().info(
            "Control físico listo. Selecciona un punto con Publish Point en RViz; "
            f"se conservará la altura actual (frame {self.world_frame})."
        )

    def on_odometry(self, msg: Odometry) -> None:
        self.odom = msg
        self.odom_received_at = time.monotonic()

    def on_clicked_point(self, msg: PointStamped) -> None:
        if msg.header.frame_id and msg.header.frame_id.lstrip("/") != self.world_frame:
            self.get_logger().error(
                f"Punto ignorado: frame '{msg.header.frame_id}' no es '{self.world_frame}'."
            )
            return
        if self.odom is None or time.monotonic() - self.odom_received_at > self.state_timeout:
            self.get_logger().warning("Punto ignorado: aún no hay odometría Gazebo reciente.")
            return

        current = self.position()
        self.start = current
        self.target = (float(msg.point.x), float(msg.point.y), current[2])
        distance = math.hypot(self.target[0] - current[0], self.target[1] - current[1])
        self.duration = max(3.0, 1.8 * distance / max(self.max_speed, 0.1))
        self.start_time = self.get_clock().now().nanoseconds / 1e9
        self.start_yaw = self.yaw()
        self.reached_since = None
        self.publish_reference_path()
        self.get_logger().info(
            f"Nuevo destino x={self.target[0]:.2f}, y={self.target[1]:.2f}, "
            f"z={self.target[2]:.2f} m; perfil cúbico de {self.duration:.1f} s."
        )

    def position(self) -> tuple[float, float, float]:
        p = self.odom.pose.pose.position
        return float(p.x), float(p.y), float(p.z)

    def yaw(self) -> float:
        q = self.odom.pose.pose.orientation
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def publish_reference_path(self) -> None:
        path = Path()
        path.header.frame_id = self.world_frame
        path.header.stamp = self.get_clock().now().to_msg()
        for i in range(51):
            s = i / 50.0
            blend = 3.0 * s * s - 2.0 * s * s * s
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = self.start[0] + blend * (self.target[0] - self.start[0])
            pose.pose.position.y = self.start[1] + blend * (self.target[1] - self.start[1])
            pose.pose.position.z = self.start[2]
            pose.pose.orientation.z = math.sin(self.start_yaw / 2.0)
            pose.pose.orientation.w = math.cos(self.start_yaw / 2.0)
            path.poses.append(pose)
        self.path_pub.publish(path)

    def control_tick(self) -> None:
        enabled = Bool()
        enabled.data = True
        self.enable_pub.publish(enabled)

        command = Twist()
        if self.odom is None or time.monotonic() - self.odom_received_at > self.state_timeout:
            self.twist_pub.publish(command)
            return

        if self.target is None:
            self.twist_pub.publish(command)
            return

        now = self.get_clock().now().nanoseconds / 1e9
        elapsed = max(0.0, now - self.start_time)
        s = min(elapsed / self.duration, 1.0)
        blend = 3.0 * s * s - 2.0 * s * s * s
        blend_rate = (6.0 * s - 6.0 * s * s) / self.duration if s < 1.0 else 0.0

        dx = self.target[0] - self.start[0]
        dy = self.target[1] - self.start[1]
        desired_x = self.start[0] + blend * dx
        desired_y = self.start[1] + blend * dy
        desired_vx = blend_rate * dx
        desired_vy = blend_rate * dy
        px, py, pz = self.position()
        world_vx = desired_vx + self.position_gain * (desired_x - px)
        world_vy = desired_vy + self.position_gain * (desired_y - py)
        world_vz = max(-0.4, min(0.4, self.position_gain * (self.target[2] - pz)))
        world_vx, world_vy, world_vz = clamp_vector(world_vx, world_vy, world_vz, self.max_speed)

        yaw = self.yaw()
        # MulticopterVelocityControl recibe velocidades lineales en el frame del cuerpo.
        q = self.odom.pose.pose.orientation
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        qx, qy, qz, qw = q.x / q_norm, q.y / q_norm, q.z / q_norm, q.w / q_norm
        # Aplicar q^-1 * v_world * q, equivalente a R_body_world * v_world.
        command.linear.x = (1 - 2 * (qy * qy + qz * qz)) * world_vx + 2 * (qx * qy + qw * qz) * world_vy + 2 * (qx * qz - qw * qy) * world_vz
        command.linear.y = 2 * (qx * qy - qw * qz) * world_vx + (1 - 2 * (qx * qx + qz * qz)) * world_vy + 2 * (qy * qz + qw * qx) * world_vz
        command.linear.z = 2 * (qx * qz + qw * qy) * world_vx + 2 * (qy * qz - qw * qx) * world_vy + (1 - 2 * (qx * qx + qy * qy)) * world_vz
        yaw_error = math.atan2(math.sin(self.start_yaw - yaw), math.cos(self.start_yaw - yaw))
        command.angular.z = max(-self.max_yaw_rate, min(self.max_yaw_rate, 1.5 * yaw_error))

        ex = self.target[0] - px
        ey = self.target[1] - py
        ez = self.target[2] - pz
        velocity = self.odom.twist.twist.linear
        speed = math.sqrt(velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z)
        if elapsed >= self.duration and math.sqrt(ex * ex + ey * ey + ez * ez) < self.position_tolerance and speed < self.velocity_tolerance:
            if self.reached_since is None:
                self.reached_since = now
            elif now - self.reached_since >= 1.0:
                self.target = None
                self.get_logger().info(
                    f"Destino alcanzado: x={px:.2f}, y={py:.2f}, z={self.position()[2]:.2f} m."
                )
                command = Twist()
        else:
            self.reached_since = None
        self.twist_pub.publish(command)


def main() -> None:
    rclpy.init()
    node = TrajectoryController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.twist_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
