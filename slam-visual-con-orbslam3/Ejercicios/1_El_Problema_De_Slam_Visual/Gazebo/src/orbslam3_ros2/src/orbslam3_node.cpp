#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "MapPoint.h"
#include "System.h"
#include "Tracking.h"

class OrbSlam3Node final : public rclcpp::Node
{
public:
  OrbSlam3Node()
  : Node("orbslam3")
  {
    const auto mode = declare_parameter<std::string>("mode", "mono");
    const auto vocabulary = declare_parameter<std::string>("vocabulary", "");
    const auto settings = declare_parameter<std::string>("settings", "");
    const auto use_viewer = declare_parameter<bool>("viewer", true);
    left_topic_ = declare_parameter<std::string>("left_topic", "/camera/left/image_raw");
    right_topic_ = declare_parameter<std::string>("right_topic", "/camera/right/image_raw");
    depth_topic_ = declare_parameter<std::string>("depth_topic", "/camera/depth/image_raw");
    imu_topic_ = declare_parameter<std::string>("imu_topic", "/camera/imu");
    frame_id_ = declare_parameter<std::string>("map_frame", "orbslam3_map");
    trajectory_file_ = declare_parameter<std::string>("trajectory_file", "KeyFrameTrajectory.txt");
    sync_tolerance_ = declare_parameter<double>("sync_tolerance", 0.03);

    if (vocabulary.empty() || settings.empty()) {
      throw std::runtime_error("Los parámetros vocabulary y settings son obligatorios");
    }
    mode_ = mode;
    const auto sensor = sensorForMode(mode);
    slam_ = std::make_unique<ORB_SLAM3::System>(vocabulary, settings, sensor, use_viewer);

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("~/pose", 10);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("~/trajectory", 10);
    points_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/tracked_map_points", 2);
    path_.header.frame_id = frame_id_;

    const auto qos = rclcpp::SensorDataQoS();
    if (mode == "mono") {
      left_sub_ = create_subscription<sensor_msgs::msg::Image>(
        left_topic_, qos, [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { processMono(msg); });
    } else if (mode == "mono_imu") {
      left_sub_ = create_subscription<sensor_msgs::msg::Image>(
        left_topic_, qos, [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
          pushImage(mono_queue_, std::move(msg));
          processMonoQueue();
        });
    } else {
      left_sub_ = create_subscription<sensor_msgs::msg::Image>(
        left_topic_, qos, [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
          pushImage(left_queue_, std::move(msg));
          processPairs();
        });
      const auto pair_topic = mode == "rgbd" || mode == "rgbd_imu" ? depth_topic_ : right_topic_;
      right_sub_ = create_subscription<sensor_msgs::msg::Image>(
        pair_topic, qos, [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
          pushImage(right_queue_, std::move(msg));
          processPairs();
        });
    }
    if (isInertial(mode)) {
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, qos, [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {
          imu_queue_.push_back(msg);
          while (imu_queue_.size() > 2000) {imu_queue_.pop_front();}
          processMonoQueue();
          processPairs();
        });
    }
    RCLCPP_INFO(get_logger(), "ORB-SLAM3 iniciado en modo %s", mode_.c_str());
  }

  ~OrbSlam3Node() override
  {
    if (slam_) {
      slam_->Shutdown();
      slam_->SaveKeyFrameTrajectoryTUM(trajectory_file_);
    }
  }

private:
  static ORB_SLAM3::System::eSensor sensorForMode(const std::string & mode)
  {
    if (mode == "mono") {return ORB_SLAM3::System::MONOCULAR;}
    if (mode == "stereo") {return ORB_SLAM3::System::STEREO;}
    if (mode == "rgbd") {return ORB_SLAM3::System::RGBD;}
    if (mode == "mono_imu") {return ORB_SLAM3::System::IMU_MONOCULAR;}
    if (mode == "stereo_imu") {return ORB_SLAM3::System::IMU_STEREO;}
    if (mode == "rgbd_imu") {return ORB_SLAM3::System::IMU_RGBD;}
    throw std::runtime_error("mode debe ser mono, stereo, rgbd, mono_imu, stereo_imu o rgbd_imu");
  }

  static bool isInertial(const std::string & mode)
  {
    return mode == "mono_imu" || mode == "stereo_imu" || mode == "rgbd_imu";
  }

  static double stamp(const builtin_interfaces::msg::Time & time)
  {
    return static_cast<double>(time.sec) + static_cast<double>(time.nanosec) * 1e-9;
  }

  void pushImage(std::deque<sensor_msgs::msg::Image::ConstSharedPtr> & queue,
    sensor_msgs::msg::Image::ConstSharedPtr msg)
  {
    queue.push_back(std::move(msg));
    while (queue.size() > 5) {queue.pop_front();}
  }

  std::vector<ORB_SLAM3::IMU::Point> collectImu(const double image_time)
  {
    std::vector<ORB_SLAM3::IMU::Point> samples;
    while (!imu_queue_.empty() && stamp(imu_queue_.front()->header.stamp) <= image_time) {
      const auto msg = imu_queue_.front();
      imu_queue_.pop_front();
      const double time = stamp(msg->header.stamp);
      if (time > last_image_time_) {
        samples.emplace_back(
          static_cast<float>(msg->linear_acceleration.x),
          static_cast<float>(msg->linear_acceleration.y),
          static_cast<float>(msg->linear_acceleration.z),
          static_cast<float>(msg->angular_velocity.x),
          static_cast<float>(msg->angular_velocity.y),
          static_cast<float>(msg->angular_velocity.z), time);
      }
    }
    last_image_time_ = image_time;
    return samples;
  }

  bool hasImuForImage(const double image_time) const
  {
    const auto count = std::count_if(
      imu_queue_.begin(), imu_queue_.end(), [this, image_time](const auto & msg) {
      const double time = stamp(msg->header.stamp);
      return time > last_image_time_ && time <= image_time;
    });
    // ORB-SLAM3 preintegrates adjacent IMU samples; one sample produces an empty interval.
    return count >= 2;
  }

  void processMono(const sensor_msgs::msg::Image::ConstSharedPtr & image)
  {
    try {
      const auto cv_image = cv_bridge::toCvCopy(image);
      const auto time = stamp(image->header.stamp);
      if (mode_ == "mono" && time <= last_image_time_) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Descarto imagen monocular con timestamp no creciente (%.9f <= %.9f)",
          time, last_image_time_);
        return;
      }
      const auto imu = mode_ == "mono_imu" ? collectImu(time) :
        std::vector<ORB_SLAM3::IMU::Point>{};
      publish(slam_->TrackMonocular(cv_image->image, time, imu), image->header.stamp);
      if (mode_ == "mono") {
        last_image_time_ = time;
      }
    } catch (const cv_bridge::Exception & error) {
      RCLCPP_ERROR(get_logger(), "cv_bridge: %s", error.what());
    }
  }

  void processMonoQueue()
  {
    while (!mono_queue_.empty() && !imu_queue_.empty()) {
      const auto image = mono_queue_.front();
      const auto image_time = stamp(image->header.stamp);
      if (stamp(imu_queue_.back()->header.stamp) < image_time) {break;}
      if (image_time <= last_image_time_) {
        mono_queue_.pop_front();
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Descarto imagen monocular con timestamp no creciente (%.9f <= %.9f)",
          image_time, last_image_time_);
        continue;
      }
      if (!hasImuForImage(image_time)) {break;}
      mono_queue_.pop_front();
      processMono(image);
    }
  }

  void processPairs()
  {
    while (!left_queue_.empty() && !right_queue_.empty()) {
      const auto left = left_queue_.front();
      const auto right = right_queue_.front();
      const double left_time = stamp(left->header.stamp);
      const double right_time = stamp(right->header.stamp);
      const double delta = left_time - right_time;
      if (std::abs(delta) > sync_tolerance_) {
        (delta < 0.0 ? left_queue_ : right_queue_).pop_front();
        continue;
      }
      const double time = 0.5 * (left_time + right_time);
      if (time <= last_image_time_) {
        left_queue_.pop_front();
        right_queue_.pop_front();
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Descarto par de imágenes con timestamp no creciente (%.9f <= %.9f)",
          time, last_image_time_);
        continue;
      }
      if (isInertial(mode_) &&
        (imu_queue_.empty() || stamp(imu_queue_.back()->header.stamp) < time))
      {
        break;
      }
      if (isInertial(mode_) && !hasImuForImage(time)) {break;}
      left_queue_.pop_front();
      right_queue_.pop_front();
      try {
        const auto image = cv_bridge::toCvCopy(left);
        const auto imu = isInertial(mode_) ? collectImu(time) :
          std::vector<ORB_SLAM3::IMU::Point>{};
        if (mode_ == "stereo" || mode_ == "stereo_imu") {
          const auto right_image = cv_bridge::toCvCopy(right);
          publish(slam_->TrackStereo(image->image, right_image->image, time, imu), left->header.stamp);
        } else {
          const auto depth = cv_bridge::toCvCopy(right);
          publish(slam_->TrackRGBD(image->image, depth->image, time, imu), left->header.stamp);
        }
        if (!isInertial(mode_)) {
          last_image_time_ = time;
        }
      } catch (const cv_bridge::Exception & error) {
        RCLCPP_ERROR(get_logger(), "cv_bridge: %s", error.what());
      }
    }
  }

  void publish(const Sophus::SE3f & tcw, const builtin_interfaces::msg::Time & time)
  {
    const auto tracking_state = slam_->GetTrackingState();
    ++processed_frames_;
    if (processed_frames_ % 30 == 0) {
      RCLCPP_INFO(
        get_logger(), "Frames procesados: %zu; estado de tracking ORB-SLAM3: %d",
        processed_frames_, static_cast<int>(tracking_state));
    }
    if (tracking_state != ORB_SLAM3::Tracking::OK) {return;}
    const Sophus::SE3f twc = tcw.inverse();
    const Eigen::Quaternionf orientation(twc.rotationMatrix());
    geometry_msgs::msg::PoseStamped pose;
    pose.header.stamp = time;
    pose.header.frame_id = frame_id_;
    pose.pose.position.x = twc.translation().x();
    pose.pose.position.y = twc.translation().y();
    pose.pose.position.z = twc.translation().z();
    pose.pose.orientation.x = orientation.x();
    pose.pose.orientation.y = orientation.y();
    pose.pose.orientation.z = orientation.z();
    pose.pose.orientation.w = orientation.w();
    pose_pub_->publish(pose);

    path_.header.stamp = time;
    path_.poses.push_back(pose);
    if (path_.poses.size() > 20000) {path_.poses.erase(path_.poses.begin());}
    path_pub_->publish(path_);

    const auto tracked = slam_->GetTrackedMapPoints();
    std::vector<Eigen::Vector3f> positions;
    positions.reserve(tracked.size());
    for (auto * point : tracked) {
      if (point != nullptr && !point->isBad()) {positions.push_back(point->GetWorldPos());}
    }
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header = pose.header;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(positions.size());
    sensor_msgs::PointCloud2Iterator<float> x(cloud, "x");
    sensor_msgs::PointCloud2Iterator<float> y(cloud, "y");
    sensor_msgs::PointCloud2Iterator<float> z(cloud, "z");
    for (const auto & position : positions) {
      *x = position.x(); *y = position.y(); *z = position.z();
      ++x; ++y; ++z;
    }
    points_pub_->publish(cloud);
  }

  std::unique_ptr<ORB_SLAM3::System> slam_;
  std::string mode_, left_topic_, right_topic_, depth_topic_, imu_topic_, frame_id_, trajectory_file_;
  double sync_tolerance_{0.03};
  double last_image_time_{-1.0};
  std::size_t processed_frames_{0};
  std::deque<sensor_msgs::msg::Image::ConstSharedPtr> left_queue_, right_queue_;
  std::deque<sensor_msgs::msg::Image::ConstSharedPtr> mono_queue_;
  std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_queue_;
  nav_msgs::msg::Path path_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr left_sub_, right_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<OrbSlam3Node>());
  } catch (const std::exception & error) {
    std::cerr << "orbslam3_node: " << error.what() << std::endl;
    rclcpp::shutdown();
    return 2;
  }
  rclcpp::shutdown();
  return 0;
}
