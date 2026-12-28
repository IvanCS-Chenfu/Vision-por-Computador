#include "lib_tray/gen_tray_pol3.hpp"

#include <actuator_msgs/msg/actuators.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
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
constexpr double kTrajectoryDuration = 10.0;
constexpr double kExcitationDuration = 3.0;

struct MissionGoal
{
  std::array<double, 4> pose;
  double duration;
};

double YawFromQuaternion(const Eigen::Quaterniond & q)
{
  return std::atan2(2.0 * (q.w() * q.z() + q.x() * q.y()),
                    1.0 - 2.0 * (q.y() * q.y() + q.z() * q.z()));
}

Eigen::Quaterniond QuaternionFromPose(const geometry_msgs::msg::Quaternion & q)
{
  Eigen::Quaterniond result(q.w, q.x, q.y, q.z);
  return result.norm() > 1e-9 ? result.normalized() : Eigen::Quaterniond::Identity();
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
    imu_excitation_ = declare_parameter<bool>("imu_excitation", false);
    world_frame_ = declare_parameter<std::string>("world_frame", "casa_orbslam3");
    mass_ = declare_parameter<double>("mass", 1.4);
    gravity_ = declare_parameter<double>("gravity", 9.81);
    inertia_values_ = declare_parameter<std::vector<double>>(
      "inertia", {0.00803107, 0.00803107, 0.015805, 0.0, 0.0, 0.0});
    arm_length_ = declare_parameter<double>("arm_length", 0.25);
    arm_angle_deg_ = declare_parameter<double>("arm_angle_deg", 45.0);
    moment_constant_ = declare_parameter<double>("moment_constant", 0.02);
    thrust_constant_ = declare_parameter<double>("thrust_constant", 8.54858e-6);
    max_motor_speed_ = declare_parameter<double>("max_motor_speed", 800.0);
    position_kp_ = declare_parameter<double>("position_kp", 2.0);
    position_kv_ = declare_parameter<double>("position_kv", 7.0);
    attitude_kr_ = declare_parameter<double>("attitude_kr", 0.1);
    attitude_kw_ = declare_parameter<double>("attitude_kw", 0.1);

    if (inertia_values_.size() != 6) {
      throw std::invalid_argument("inertia debe contener [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]");
    }
    inertia_ << inertia_values_[0], inertia_values_[3], inertia_values_[4],
      inertia_values_[3], inertia_values_[1], inertia_values_[5],
      inertia_values_[4], inertia_values_[5], inertia_values_[2];

    pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/sensor/GT/pose", rclcpp::QoS(20),
      std::bind(&TrajectoryForceController::OnGroundTruthPose, this, std::placeholders::_1));
    velocity_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/sensor/GT/vel", rclcpp::QoS(20),
      std::bind(&TrajectoryForceController::OnGroundTruthVelocity, this, std::placeholders::_1));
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
    initialization_mission_ = {
      {{{-8.5, -8.5, 0.65, kPi / 2.0}}, kExcitationDuration},
      {{{-9.5, -7.8, 0.95, kPi / 2.0}}, kExcitationDuration},
      {{{-8.0, -9.0, 0.65, kPi / 2.0}}, kExcitationDuration},
      {{{-10.0, -10.0, 0.55, kPi / 2.0}}, kExcitationDuration}};
    mission_ = {
      {{{-6.0, -10.0, 1.0, kPi / 2.0}}, kTrajectoryDuration},
      {{{6.0, -10.0, 1.0, kPi / 2.0}}, kTrajectoryDuration}};
    RCLCPP_INFO(get_logger(),
      "Control geométrico activo: Ground Truth pose/velocidad, GenTrayPol3 C++ y tramos de %.0f s.",
      kTrajectoryDuration);
  }

private:
  void OnGroundTruthPose(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
  {
    pose_ = *msg;
    last_pose_receive_ = std::chrono::steady_clock::now();
  }

  void OnGroundTruthVelocity(const geometry_msgs::msg::TwistStamped::SharedPtr msg)
  {
    velocity_ = *msg;
    last_velocity_receive_ = std::chrono::steady_clock::now();
  }

  bool GroundTruthReady() const
  {
    const auto now = std::chrono::steady_clock::now();
    return pose_ && velocity_ && now - last_pose_receive_ <= 500ms &&
      now - last_velocity_receive_ <= 500ms;
  }

  bool ValidFrame(const std::string & frame) const
  {
    return frame.empty() || frame == world_frame_ || frame == "/" + world_frame_;
  }

  Vector3d Position() const
  {
    const auto & p = pose_->pose.position;
    return {p.x, p.y, p.z};
  }

  Vector3d VelocityWorld() const
  {
    const auto & v = velocity_->twist.linear;
    return {v.x, v.y, v.z};
  }

  Vector3d AngularVelocityWorld() const
  {
    const auto & w = velocity_->twist.angular;
    return {w.x, w.y, w.z};
  }

  Matrix3d Rotation() const
  {
    return QuaternionFromPose(pose_->pose.orientation).toRotationMatrix();
  }

  double Yaw() const
  {
    return YawFromQuaternion(QuaternionFromPose(pose_->pose.orientation));
  }

  void OnClickedPoint(const geometry_msgs::msg::PointStamped::SharedPtr msg)
  {
    if (!ValidFrame(msg->header.frame_id) || !GroundTruthReady()) {
      RCLCPP_WARN(get_logger(), "Punto ignorado: frame o Ground Truth no disponible.");
      return;
    }
    RequestManualGoal({msg->point.x, msg->point.y, Position().z()}, Yaw(), "Publish Point");
  }

  void OnGoalPose(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
  {
    if (!ValidFrame(msg->header.frame_id) || !GroundTruthReady()) {
      RCLCPP_WARN(get_logger(), "Pose ignorada: frame o Ground Truth no disponible.");
      return;
    }
    RequestManualGoal({msg->pose.position.x, msg->pose.position.y, msg->pose.position.z},
      YawFromQuaternion(QuaternionFromPose(msg->pose.orientation)), "PoseStamped");
  }

  void RequestManualGoal(const Vector3d & target, double target_yaw, const std::string & source)
  {
    if (imu_excitation_ && initialization_index_ < initialization_mission_.size()) {
      pending_manual_goal_ = MissionGoal{
        {target.x(), target.y(), target.z(), target_yaw}, kTrajectoryDuration};
      goal_seen_ = true;
      RCLCPP_INFO(get_logger(),
        "Destino manual recibido; primero ejecutaré la excitación IMU y después iré al destino.");
      return;
    }
    StartGoal(target, target_yaw, source);
  }

  void StartGoal(const Vector3d & target, double target_yaw, const std::string & source,
    double duration = kTrajectoryDuration)
  {
    const Vector3d p0 = Position();
    const Vector3d v0 = VelocityWorld();
    const double yaw0 = Yaw();
    const double yaw_delta = std::atan2(std::sin(target_yaw - yaw0),
      std::cos(target_yaw - yaw0));
    trajectory_.calcular_trayectoria(
      {p0.x(), p0.y(), p0.z(), yaw0},
      {target.x(), target.y(), target.z(), yaw0 + yaw_delta},
      {v0.x(), v0.y(), v0.z(), AngularVelocityWorld().z()},
      {0.0, 0.0, 0.0, 0.0},
      {duration, duration, duration, duration},
      {true, true, true, true});
    trajectory_duration_ = duration;
    target_ = target;
    target_yaw_ = yaw0 + yaw_delta;
    hold_position_ = target;
    hold_yaw_ = target_yaw_;
    trajectory_start_ = get_clock()->now();
    active_ = true;
    goal_seen_ = true;
    reached_since_.reset();
    PublishReferencePath();
    RCLCPP_INFO(get_logger(),
      "Nuevo destino (%s): (%.2f, %.2f, %.2f), yaw %.1f deg; tf=%.1f s.",
      source.c_str(), target.x(), target.y(), target.z(), target_yaw * 180.0 / kPi, duration);
  }

  void StartNextMissionGoal()
  {
    if (imu_excitation_ && initialization_index_ < initialization_mission_.size() &&
      (auto_mission_ || pending_manual_goal_))
    {
      const auto & goal = initialization_mission_[initialization_index_++];
      StartGoal({goal.pose[0], goal.pose[1], goal.pose[2]}, goal.pose[3],
        "excitación IMU " + std::to_string(initialization_index_) + "/" +
        std::to_string(initialization_mission_.size()), goal.duration);
      return;
    }
    if (pending_manual_goal_) {
      const auto goal = *pending_manual_goal_;
      pending_manual_goal_.reset();
      StartGoal({goal.pose[0], goal.pose[1], goal.pose[2]}, goal.pose[3],
        "destino manual", goal.duration);
      return;
    }
    if (!auto_mission_ || mission_index_ >= mission_.size()) {
      return;
    }
    const auto & goal = mission_[mission_index_++];
    StartGoal({goal.pose[0], goal.pose[1], goal.pose[2]}, goal.pose[3], "misión " +
      std::to_string(mission_index_) + "/" + std::to_string(mission_.size()), goal.duration);
  }

  Matrix3d DesiredRotation(const Vector3d & force_world, double yaw,
    double yaw_rate, Matrix3d & desired_rotation_dot) const
  {
    const double force_norm = std::max(force_world.norm(), 1e-8);
    const Vector3d b3 = force_world / force_norm;
    const Vector3d b3_dot =
      (Matrix3d::Identity() - b3 * b3.transpose()) * desired_force_jerk_ / force_norm;
    const Vector3d heading(std::cos(yaw), std::sin(yaw), 0.0);
    const Vector3d heading_dot = yaw_rate * Vector3d(-std::sin(yaw), std::cos(yaw), 0.0);
    const Vector3d h = b3.cross(heading);
    const Vector3d h_dot = b3_dot.cross(heading) + b3.cross(heading_dot);
    const double h_norm = std::max(h.norm(), 1e-8);
    const Vector3d b2 = h / h_norm;
    const Vector3d b2_dot = (Matrix3d::Identity() - b2 * b2.transpose()) * h_dot / h_norm;
    const Vector3d b1 = b2.cross(b3);
    const Vector3d b1_dot = b2_dot.cross(b3) + b2.cross(b3_dot);

    Matrix3d desired;
    desired.col(0) = b1;
    desired.col(1) = b2;
    desired.col(2) = b3;
    desired_rotation_dot.col(0) = b1_dot;
    desired_rotation_dot.col(1) = b2_dot;
    desired_rotation_dot.col(2) = b3_dot;
    return desired;
  }

  void PublishMotorSpeeds(const Vector3d & force_world, double desired_yaw,
    double desired_yaw_rate)
  {
    const Matrix3d rotation = Rotation();
    Matrix3d desired_rotation_dot;
    const Matrix3d desired_rotation = DesiredRotation(
      force_world, desired_yaw, desired_yaw_rate, desired_rotation_dot);
    const Vector3d omega_desired = Vee(desired_rotation.transpose() * desired_rotation_dot);
    const Vector3d omega_body = rotation.transpose() * AngularVelocityWorld();
    const Matrix3d attitude_skew = 0.5 *
      (desired_rotation.transpose() * rotation - rotation.transpose() * desired_rotation);
    const Vector3d attitude_error = Vee(attitude_skew);
    const Vector3d angular_velocity_error = omega_body -
      rotation.transpose() * desired_rotation * omega_desired;
    const Vector3d torque = -attitude_kr_ * attitude_error -
      attitude_kw_ * angular_velocity_error + omega_body.cross(inertia_ * omega_body);
    const double collective = std::clamp(force_world.dot(rotation.col(2)), 0.0,
      4.0 * thrust_constant_ * max_motor_speed_ * max_motor_speed_);

    const double arm_x = arm_length_ * std::cos(arm_angle_deg_ * kPi / 180.0);
    const double arm_y = arm_length_ * std::sin(arm_angle_deg_ * kPi / 180.0);
    Matrix4d allocation;
    allocation << 1.0, 1.0, 1.0, 1.0,
      arm_y, arm_y, -arm_y, -arm_y,
      -arm_x, arm_x, arm_x, -arm_x,
      -moment_constant_, moment_constant_, -moment_constant_, moment_constant_;
    const Vector4d rotor_thrust = allocation.fullPivLu().solve(
      Vector4d(collective, torque.x(), torque.y(), torque.z()));

    actuator_msgs::msg::Actuators command;
    command.velocity.reserve(4);
    for (Eigen::Index i = 0; i < 4; ++i) {
      const double thrust = std::clamp(rotor_thrust[i], 0.0,
        thrust_constant_ * max_motor_speed_ * max_motor_speed_);
      command.velocity.push_back(std::sqrt(thrust / thrust_constant_));
    }
    motor_pub_->publish(command);
  }

  void PublishHover()
  {
    if (!GroundTruthReady()) {
      return;
    }
    const Vector3d force = mass_ * (position_kp_ * (hold_position_ - Position()) -
      position_kv_ * VelocityWorld() + Vector3d(0.0, 0.0, gravity_));
    desired_force_jerk_.setZero();
    PublishMotorSpeeds(force, hold_yaw_, 0.0);
  }

  void PublishReferencePath()
  {
    nav_msgs::msg::Path path;
    path.header.frame_id = world_frame_;
    path.header.stamp = get_clock()->now();
    for (int i = 0; i <= 100; ++i) {
      const auto sample = trajectory_.evaluar(trajectory_duration_ * i / 100.0);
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

  void ControlTick()
  {
    if (!GroundTruthReady()) {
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
    const Vector3d desired_jerk(samples[0][3], samples[1][3], samples[2][3]);
    const double desired_yaw = samples[3][0];
    const double desired_yaw_rate = samples[3][1];
    const Vector3d position_error = desired_position - Position();
    const Vector3d velocity_error = desired_velocity - VelocityWorld();
    const Vector3d force = mass_ * (desired_acceleration + position_kp_ * position_error +
      position_kv_ * velocity_error + Vector3d(0.0, 0.0, gravity_));
    desired_force_jerk_ = mass_ * desired_jerk;
    PublishMotorSpeeds(force, desired_yaw, desired_yaw_rate);

    const double yaw_error = std::atan2(std::sin(target_yaw_ - Yaw()),
      std::cos(target_yaw_ - Yaw()));
    const bool settled = elapsed >= trajectory_duration_ && position_error.norm() < 0.15 &&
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
  }

  bool auto_mission_{true};
  bool imu_excitation_{false};
  bool active_{false};
  bool goal_seen_{false};
  std::string world_frame_;
  double mass_{1.4};
  double gravity_{9.81};
  double arm_length_{0.25};
  double arm_angle_deg_{45.0};
  double moment_constant_{0.02};
  double thrust_constant_{8.54858e-6};
  double max_motor_speed_{800.0};
  double position_kp_{2.0};
  double position_kv_{7.0};
  double attitude_kr_{0.1};
  double attitude_kw_{0.1};
  double target_yaw_{0.0};
  double trajectory_duration_{kTrajectoryDuration};
  double hold_yaw_{0.0};
  std::vector<double> inertia_values_;
  Matrix3d inertia_{Matrix3d::Identity()};
  Vector3d target_{Vector3d::Zero()};
  Vector3d hold_position_{Vector3d::Zero()};
  Vector3d desired_force_jerk_{Vector3d::Zero()};
  std::optional<geometry_msgs::msg::PoseStamped> pose_;
  std::optional<geometry_msgs::msg::TwistStamped> velocity_;
  std::chrono::steady_clock::time_point last_pose_receive_{};
  std::chrono::steady_clock::time_point last_velocity_receive_{};
  std::vector<MissionGoal> initialization_mission_;
  std::vector<MissionGoal> mission_;
  std::size_t initialization_index_{0};
  std::size_t mission_index_{0};
  std::optional<MissionGoal> pending_manual_goal_;
  lib_tray::GenTrayPol3 trajectory_;
  rclcpp::Time trajectory_start_{0, 0, RCL_ROS_TIME};
  std::optional<rclcpp::Time> reached_since_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_sub_;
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
