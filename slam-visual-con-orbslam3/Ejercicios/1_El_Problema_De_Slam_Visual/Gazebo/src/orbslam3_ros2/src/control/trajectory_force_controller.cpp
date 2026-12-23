#include "lib_tray/gen_tray_pol3.hpp"

#include <actuator_msgs/msg/actuators.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using Eigen::Matrix3d;
using Eigen::Matrix4d;
using Eigen::Vector3d;
using Eigen::Vector4d;
using namespace std::chrono_literals;

namespace
{
constexpr double kPi = 3.14159265358979323846;
// La masa total del modelo es 1,4 kg: 1,2 kg del cuerpo y 0,2 kg de los rotores.
constexpr double kMass = 1.4;
constexpr double kGravity = 9.81;
constexpr double kArmX = 0.18;
constexpr double kArmY = 0.18;
constexpr double kThrustConstant = 8.54858e-6;
constexpr double kMomentConstant = 0.016;
constexpr double kMaxMotorSpeed = 800.0;
constexpr double kTrajectoryDuration = 20.0;
constexpr double kPositionKp = 2.5;
constexpr double kPositionKv = 5.0;
constexpr double kAttitudeKp = 0.5;
constexpr double kAttitudeKv = 0.5;

double YawFromQuaternion(const Eigen::Quaterniond & q)
{
  return std::atan2(2.0 * (q.w() * q.z() + q.x() * q.y()),
                    1.0 - 2.0 * (q.y() * q.y() + q.z() * q.z()));
}

Eigen::Quaterniond QuaternionFromPose(const geometry_msgs::msg::Quaternion & q)
{
  return Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized();
}

Vector3d Vee(const Matrix3d & m)
{
  return {m(2, 1), m(0, 2), m(1, 0)};
}
}

class TrajectoryForceController final : public rclcpp::Node
{
public:
  TrajectoryForceController()
  : Node("orbslam3_lab_trajectory_force_controller"), trajectory_(4)
  {
    auto_mission_ = declare_parameter<bool>("auto_mission", true);
    world_frame_ = declare_parameter<std::string>("world_frame", "casa_orbslam3");
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/orbslam3_drone/odometry", rclcpp::QoS(20),
      std::bind(&TrajectoryForceController::OnOdometry, this, std::placeholders::_1));
    point_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
      "/clicked_point", 10,
      std::bind(&TrajectoryForceController::OnClickedPoint, this, std::placeholders::_1));
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/drone/goal_pose", 10,
      std::bind(&TrajectoryForceController::OnGoalPose, this, std::placeholders::_1));
    motor_pub_ = create_publisher<actuator_msgs::msg::Actuators>(
      "/orbslam3_drone/gazebo/command/motor_speed", 10);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("/drone/commanded_path", 10);
    timer_ = create_wall_timer(20ms, std::bind(&TrajectoryForceController::ControlTick, this));
    mission_ = {{-6.0, -10.0, 1.0, kPi / 2.0}, {6.0, -10.0, 1.0, kPi / 2.0}};
    RCLCPP_INFO(get_logger(),
      "Control de fuerzas activo: odometría Ground Truth de Gazebo, GenTrayPol3 C++ y tramos de %.0f s.",
      kTrajectoryDuration);
  }

private:
  void OnOdometry(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    odom_ = *msg;
    last_odom_ = std::chrono::steady_clock::now();
  }

  void OnClickedPoint(const geometry_msgs::msg::PointStamped::SharedPtr msg)
  {
    if (!ValidFrame(msg->header.frame_id) || !odom_) {
      RCLCPP_WARN(get_logger(), "Punto ignorado: frame o Ground Truth no disponible.");
      return;
    }
    const auto p = odom_->pose.pose.position;
    StartGoal({msg->point.x, msg->point.y, p.z}, Yaw(), "Publish Point");
  }

  void OnGoalPose(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
  {
    if (!ValidFrame(msg->header.frame_id) || !odom_) {
      RCLCPP_WARN(get_logger(), "Pose ignorada: frame o Ground Truth no disponible.");
      return;
    }
    StartGoal({msg->pose.position.x, msg->pose.position.y, msg->pose.position.z},
      YawFromQuaternion(QuaternionFromPose(msg->pose.orientation)), "PoseStamped");
  }

  bool ValidFrame(const std::string & frame) const
  {
    return frame.empty() || frame == world_frame_ || frame == "/" + world_frame_;
  }

  Vector3d Position() const
  {
    const auto & p = odom_->pose.pose.position;
    return {p.x, p.y, p.z};
  }

  Vector3d VelocityWorld() const
  {
    const auto & t = odom_->twist.twist.linear;
    const auto q = QuaternionFromPose(odom_->pose.pose.orientation);
    return q * Vector3d(t.x, t.y, t.z);
  }

  double Yaw() const
  {
    return YawFromQuaternion(QuaternionFromPose(odom_->pose.pose.orientation));
  }

  Vector3d AngularVelocityBody() const
  {
    const auto & w = odom_->twist.twist.angular;
    return {w.x, w.y, w.z};
  }

  double AngularVelocityWorldZ() const
  {
    const auto q = QuaternionFromPose(odom_->pose.pose.orientation);
    return (q * AngularVelocityBody()).z();
  }

  void StartGoal(const Vector3d & target, double target_yaw, const std::string & source)
  {
    const Vector3d p0 = Position();
    const Vector3d v0 = VelocityWorld();
    const double yaw0 = Yaw();
    const double yaw_delta = std::atan2(std::sin(target_yaw - yaw0),
      std::cos(target_yaw - yaw0));
    trajectory_.calcular_trayectoria(
      {p0.x(), p0.y(), p0.z(), yaw0},
      {target.x(), target.y(), target.z(), yaw0 + yaw_delta},
      {v0.x(), v0.y(), v0.z(), AngularVelocityWorldZ()},
      {0.0, 0.0, 0.0, 0.0},
      {kTrajectoryDuration, kTrajectoryDuration, kTrajectoryDuration, kTrajectoryDuration},
      {true, true, true, true});
    target_ = target;
    target_yaw_ = yaw0 + yaw_delta;
    hold_position_ = target;
    hold_yaw_ = target_yaw_;
    trajectory_start_ = get_clock()->now();
    active_ = true;
    goal_seen_ = true;
    reached_since_.reset();
    PublishReferencePath();
    RCLCPP_INFO(get_logger(), "Nuevo destino (%s): (%.2f, %.2f, %.2f), yaw %.1f deg; tf=20 s.",
      source.c_str(), target.x(), target.y(), target.z(), target_yaw * 180.0 / kPi);
  }

  void StartNextMissionGoal()
  {
    if (!auto_mission_ || mission_index_ >= mission_.size()) {
      return;
    }
    const auto & goal = mission_[mission_index_++];
    StartGoal({goal[0], goal[1], goal[2]}, goal[3], "misión " +
      std::to_string(mission_index_) + "/" + std::to_string(mission_.size()));
  }

  Matrix3d DesiredRotation(const Vector3d & force_world, double yaw) const
  {
    Vector3d b3 = force_world.normalized();
    const Vector3d heading(std::cos(yaw), std::sin(yaw), 0.0);
    Vector3d b2 = b3.cross(heading);
    if (b2.norm() < 1e-6) {
      b2 = b3.cross(Vector3d::UnitY());
    }
    b2.normalize();
    const Vector3d b1 = b2.cross(b3).normalized();
    Matrix3d desired;
    desired.col(0) = b1;
    desired.col(1) = b2;
    desired.col(2) = b3;
    return desired;
  }

  void PublishReferencePath()
  {
    nav_msgs::msg::Path path;
    path.header.frame_id = world_frame_;
    const auto now_ns = get_clock()->now().nanoseconds();
    path.header.stamp.sec = static_cast<int32_t>(now_ns / 1000000000LL);
    path.header.stamp.nanosec = static_cast<uint32_t>(now_ns % 1000000000LL);
    for (int i = 0; i <= 100; ++i) {
      const auto sample = trajectory_.evaluar(kTrajectoryDuration * i / 100.0);
      geometry_msgs::msg::PoseStamped pose;
      pose.header = path.header;
      pose.pose.position.x = sample[0][0];
      pose.pose.position.y = sample[1][0];
      pose.pose.position.z = sample[2][0];
      pose.pose.orientation.z = std::sin(sample[3][0] / 2.0);
      pose.pose.orientation.w = std::cos(sample[3][0] / 2.0);
      path.poses.push_back(pose);
    }
    path_pub_->publish(path);
  }

  void PublishMotorSpeeds(const Vector3d & force_world, double desired_yaw)
  {
    const auto q = QuaternionFromPose(odom_->pose.pose.orientation);
    const Matrix3d rotation = q.toRotationMatrix();
    const Matrix3d desired_rotation = DesiredRotation(force_world, desired_yaw);
    const Matrix3d attitude_skew = 0.5 *
      (desired_rotation.transpose() * rotation - rotation.transpose() * desired_rotation);
    const Vector3d attitude_error = Vee(attitude_skew);
    const Vector3d torque = -kAttitudeKp * attitude_error -
      kAttitudeKv * AngularVelocityBody();
    const double collective = std::clamp(force_world.dot(rotation.col(2)), 0.0,
      4.0 * kThrustConstant * kMaxMotorSpeed * kMaxMotorSpeed);

    Matrix4d allocation;
    allocation << 1.0, 1.0, 1.0, 1.0,
      kArmY, -kArmY, -kArmY, kArmY,
      -kArmX, kArmX, -kArmX, kArmX,
      -kMomentConstant, -kMomentConstant, kMomentConstant, kMomentConstant;
    const Vector4d rotor_thrust = allocation.fullPivLu().solve(
      Vector4d(collective, torque.x(), torque.y(), torque.z()));

    actuator_msgs::msg::Actuators command;
    command.velocity.reserve(4);
    for (Eigen::Index i = 0; i < 4; ++i) {
      const double thrust = std::clamp(rotor_thrust[i], 0.0,
        kThrustConstant * kMaxMotorSpeed * kMaxMotorSpeed);
      command.velocity.push_back(std::sqrt(thrust / kThrustConstant));
    }
    motor_pub_->publish(command);
  }

  void PublishHover()
  {
    if (!odom_) {
      return;
    }
    const Vector3d force = kMass * (kPositionKp * (hold_position_ - Position()) -
      kPositionKv * VelocityWorld() + Vector3d(0.0, 0.0, kGravity));
    PublishMotorSpeeds(force, hold_yaw_);
  }

  void ControlTick()
  {
    if (!odom_ || std::chrono::steady_clock::now() - last_odom_ > 500ms) {
      return;
    }
    if (!active_) {
      StartNextMissionGoal();
      if (!active_) {
        if (goal_seen_) {
          PublishHover();
        }
        return;
      }
    }

    const double elapsed = std::max(0.0,
      (get_clock()->now() - trajectory_start_).seconds());
    const auto samples = trajectory_.evaluar(elapsed);
    const Vector3d desired_position(samples[0][0], samples[1][0], samples[2][0]);
    const Vector3d desired_velocity(samples[0][1], samples[1][1], samples[2][1]);
    const Vector3d desired_acceleration(samples[0][2], samples[1][2], samples[2][2]);
    const double desired_yaw = samples[3][0];
    const double yaw_rate = samples[3][1];
    const Vector3d position_error = desired_position - Position();
    const Vector3d velocity_error = desired_velocity - VelocityWorld();
    Vector3d force = kMass * (desired_acceleration + kPositionKp * position_error +
      kPositionKv * velocity_error + Vector3d(0.0, 0.0, kGravity));
    force.z() = std::max(force.z(), 0.15 * kMass * kGravity);
    PublishMotorSpeeds(force, desired_yaw);

    const double yaw_error = std::atan2(std::sin(target_yaw_ - Yaw()),
      std::cos(target_yaw_ - Yaw()));
    const bool settled = elapsed >= kTrajectoryDuration && position_error.norm() < 0.15 &&
      VelocityWorld().norm() < 0.15 && std::abs(yaw_error) < 0.07;
    if (settled) {
      if (!reached_since_) {
        reached_since_ = get_clock()->now();
      } else if ((get_clock()->now() - *reached_since_).seconds() > 0.8) {
        RCLCPP_INFO(get_logger(), "Destino alcanzado: x=%.2f, y=%.2f, z=%.2f, yaw=%.1f deg.",
          Position().x(), Position().y(), Position().z(), Yaw() * 180.0 / kPi);
        active_ = false;
        reached_since_.reset();
      }
    } else {
      reached_since_.reset();
    }
    (void)yaw_rate;
  }

  bool auto_mission_{true};
  std::string world_frame_;
  std::optional<nav_msgs::msg::Odometry> odom_;
  std::chrono::steady_clock::time_point last_odom_{};
  std::vector<std::array<double, 4>> mission_;
  std::size_t mission_index_{0};
  lib_tray::GenTrayPol3 trajectory_;
  Vector3d target_{Vector3d::Zero()};
  Vector3d hold_position_{Vector3d::Zero()};
  double target_yaw_{0.0};
  double hold_yaw_{0.0};
  bool active_{false};
  bool goal_seen_{false};
  rclcpp::Time trajectory_start_{0, 0, RCL_ROS_TIME};
  std::optional<rclcpp::Time> reached_since_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr point_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Publisher<actuator_msgs::msg::Actuators>::SharedPtr motor_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TrajectoryForceController>());
  rclcpp::shutdown();
  return 0;
}
