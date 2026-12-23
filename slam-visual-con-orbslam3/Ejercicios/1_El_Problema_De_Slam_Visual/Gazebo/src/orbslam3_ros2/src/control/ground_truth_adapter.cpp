#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>

#include <Eigen/Geometry>

#include <functional>
#include <string>

class GroundTruthAdapter final : public rclcpp::Node
{
public:
  GroundTruthAdapter()
  : Node("orbslam3_ground_truth_adapter")
  {
    world_frame_ = declare_parameter<std::string>("world_frame", "casa_orbslam3");
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/orbslam3_drone/odometry", rclcpp::QoS(20),
      std::bind(&GroundTruthAdapter::OnOdometry, this, std::placeholders::_1));
    pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/sensor/GT/pose", 10);
    velocity_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/sensor/GT/vel", 10);
  }

private:
  void OnOdometry(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = msg->header;
    pose.header.frame_id = world_frame_;
    pose.pose = msg->pose.pose;
    pose_pub_->publish(pose);

    // Gazebo OdometryPublisher reports twist in child_frame_id. The reference
    // project's Ground Truth plugin uses world-frame velocity (frame_propio=false).
    const auto & qmsg = msg->pose.pose.orientation;
    const Eigen::Quaterniond q(qmsg.w, qmsg.x, qmsg.y, qmsg.z);
    const Eigen::Vector3d linear_body(
      msg->twist.twist.linear.x, msg->twist.twist.linear.y, msg->twist.twist.linear.z);
    const Eigen::Vector3d angular_body(
      msg->twist.twist.angular.x, msg->twist.twist.angular.y, msg->twist.twist.angular.z);
    const Eigen::Vector3d linear_world = q.normalized() * linear_body;
    const Eigen::Vector3d angular_world = q.normalized() * angular_body;

    geometry_msgs::msg::TwistStamped velocity;
    velocity.header = pose.header;
    velocity.twist.linear.x = linear_world.x();
    velocity.twist.linear.y = linear_world.y();
    velocity.twist.linear.z = linear_world.z();
    velocity.twist.angular.x = angular_world.x();
    velocity.twist.angular.y = angular_world.y();
    velocity.twist.angular.z = angular_world.z();
    velocity_pub_->publish(velocity);
  }

  std::string world_frame_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr velocity_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<GroundTruthAdapter>());
  rclcpp::shutdown();
  return 0;
}
