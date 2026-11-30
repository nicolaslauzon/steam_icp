#include "steam_icp/datasets/bench.hpp"

#include <glog/logging.h>

#include <cmath>
#include <sensor_msgs/point_cloud2_iterator.hpp>

namespace steam_icp {

namespace {

constexpr const char *kImuTopic = "/bench/imu";
constexpr const char *kScanTopic = "/bench/scan";
constexpr const char *kEndTopic = "/bench/end";
constexpr const char *kOdomTopic = "/bench/odom";
constexpr const char *kCloudTopic = "/bench/cloud";

double toSec(const builtin_interfaces::msg::Time &t) { return static_cast<double>(t.sec) + 1e-9 * t.nanosec; }

builtin_interfaces::msg::Time toStamp(double sec) {
  builtin_interfaces::msg::Time t;
  const auto whole = static_cast<int64_t>(std::floor(sec));
  t.sec = static_cast<int32_t>(whole);
  t.nanosec = static_cast<uint32_t>(std::llround((sec - static_cast<double>(whole)) * 1e9));
  if (t.nanosec >= 1000000000u) {
    t.sec += 1;
    t.nanosec -= 1000000000u;
  }
  return t;
}

}  // namespace

BenchSequence::BenchSequence(const Options &options) : Sequence(options) {
  node_ = std::make_shared<rclcpp::Node>("lio_bench_sequence");
  const auto reliable = rclcpp::QoS(rclcpp::KeepLast(10000)).reliable();
  imu_sub_ = node_->create_subscription<sensor_msgs::msg::Imu>(
      kImuTopic, reliable, [this](const sensor_msgs::msg::Imu &msg) { onImu(msg); });
  scan_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
      kScanTopic, reliable, [this](const sensor_msgs::msg::PointCloud2 &msg) { onScan(msg); });
  end_sub_ =
      node_->create_subscription<std_msgs::msg::Empty>(kEndTopic, reliable, [this](const std_msgs::msg::Empty &) {
        std::lock_guard<std::mutex> lock(mutex_);
        end_ = true;
        cv_.notify_all();
      });
  odom_pub_ = node_->create_publisher<nav_msgs::msg::Odometry>(kOdomTopic, reliable);
  cloud_pub_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>(kCloudTopic, reliable);
  executor_.add_node(node_);
  spinner_ = std::thread([this]() { executor_.spin(); });
}

BenchSequence::~BenchSequence() {
  executor_.cancel();
  if (spinner_.joinable()) spinner_.join();
}

void BenchSequence::onImu(const sensor_msgs::msg::Imu &msg) {
  std::lock_guard<std::mutex> lock(mutex_);
  imu_.push_back({toSec(msg.header.stamp),
                  Eigen::Vector3d(msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z),
                  Eigen::Vector3d(msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z)});
  cv_.notify_all();
}

void BenchSequence::onScan(const sensor_msgs::msg::PointCloud2 &msg) {
  RawScan scan;
  scan.points.reserve(msg.width * msg.height);
  scan.times.reserve(msg.width * msg.height);
  sensor_msgs::PointCloud2ConstIterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
  sensor_msgs::PointCloud2ConstIterator<double> t(msg, "timestamp");
  for (; x != x.end(); ++x, ++y, ++z, ++t) {
    if (!std::isfinite(*x) || !std::isfinite(*y) || !std::isfinite(*z)) continue;
    const Eigen::Vector3d p(*x, *y, *z);
    const double range = p.norm();
    if (range < options_.min_dist_sensor_center || range > options_.max_dist_sensor_center) continue;
    scan.points.push_back(p);
    scan.times.push_back(*t);
  }
  std::lock_guard<std::mutex> lock(mutex_);
  scans_.push_back(std::move(scan));
  cv_.notify_all();
}

bool BenchSequence::hasNext() const {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this]() { return !scans_.empty() || end_; });
  return !scans_.empty();
}

DataFrame BenchSequence::next() {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this]() { return !scans_.empty() || end_; });
  if (scans_.empty()) throw std::runtime_error("No more frames in sequence");
  RawScan scan = std::move(scans_.front());
  scans_.pop_front();
  if (scan.points.empty()) throw std::runtime_error("scan without points after the range filter");

  double tmin = std::numeric_limits<double>::max(), tmax = std::numeric_limits<double>::lowest();
  for (const double t : scan.times) {
    tmin = std::min(tmin, t);
    tmax = std::max(tmax, t);
  }
  // the scan's IMU is the samples up to its last point
  cv_.wait(lock, [this, tmax]() { return end_ || (!imu_.empty() && imu_.back().time >= tmax); });

  if (!have_ref_) {
    t_ref_ = std::floor(tmin);
    have_ref_ = true;
  }

  DataFrame frame;
  frame.timestamp = 0.5 * (tmin + tmax) - t_ref_;  // the odometry evaluates the scan's mid pose strictly inside it
  frame.pointcloud.reserve(scan.points.size());
  const double span = std::max(tmax - tmin, 1e-9);
  for (size_t i = 0; i < scan.points.size(); i++) {
    Point3D p;
    p.raw_pt = scan.points[i];
    p.pt = scan.points[i];
    p.timestamp = scan.times[i] - t_ref_;
    p.alpha_timestamp = (scan.times[i] - tmin) / span;
    frame.pointcloud.push_back(p);
  }
  // as the other sequences: the IMU samples in [tmin, tmax)
  while (!imu_.empty() && imu_.front().time < tmin) imu_.pop_front();
  while (!imu_.empty() && imu_.front().time < tmax) {
    frame.imu_data_vec.emplace_back(imu_.front().time - t_ref_, imu_.front().ang_vel, imu_.front().lin_acc);
    imu_.pop_front();
  }
  last_points_ = frame.pointcloud;
  last_tmax_ = tmax;
  curr_frame_++;
  return frame;
}

void BenchSequence::publish(const Odometry::RegistrationSummary &summary, const Eigen::Matrix4d &T_sr) {
  Eigen::Matrix4d T_ms = Eigen::Matrix4d::Identity();
  T_ms.block<3, 3>(0, 0) = summary.R_ms;
  T_ms.block<3, 1>(0, 3) = summary.t_ms;
  if (!have_prev_) prev_T_ms_ = T_ms;  // the first scan starts where it ends

  // the scan deskewed into the map: its pose interpolated between the previous scan's end and its own
  const Eigen::Quaterniond q_begin(Eigen::Matrix3d(prev_T_ms_.block<3, 3>(0, 0)));
  const Eigen::Quaterniond q_end(Eigen::Matrix3d(T_ms.block<3, 3>(0, 0)));
  const Eigen::Vector3d t_begin = prev_T_ms_.block<3, 1>(0, 3);
  const Eigen::Vector3d t_end = T_ms.block<3, 1>(0, 3);

  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.stamp = toStamp(last_tmax_);
  cloud.header.frame_id = "map";
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(last_points_.size());
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  for (const auto &point : last_points_) {
    const double a = point.alpha_timestamp;
    const Eigen::Matrix3d R = q_begin.slerp(a, q_end).normalized().toRotationMatrix();
    const Eigen::Vector3d p = R * point.raw_pt + (1.0 - a) * t_begin + a * t_end;
    *x = static_cast<float>(p.x());
    *y = static_cast<float>(p.y());
    *z = static_cast<float>(p.z());
    ++x;
    ++y;
    ++z;
  }

  // the robot frame (the IMU's) in the map: T_mr = T_ms * T_sr
  const Eigen::Matrix4d T_mr = T_ms * T_sr;
  const Eigen::Quaterniond q(Eigen::Matrix3d(T_mr.block<3, 3>(0, 0)));
  nav_msgs::msg::Odometry odom;
  odom.header.stamp = cloud.header.stamp;
  odom.header.frame_id = "map";
  odom.child_frame_id = "imu";
  odom.pose.pose.position.x = T_mr(0, 3);
  odom.pose.pose.position.y = T_mr(1, 3);
  odom.pose.pose.position.z = T_mr(2, 3);
  odom.pose.pose.orientation.x = q.x();
  odom.pose.pose.orientation.y = q.y();
  odom.pose.pose.orientation.z = q.z();
  odom.pose.pose.orientation.w = q.w();

  prev_T_ms_ = T_ms;
  have_prev_ = true;
  cloud_pub_->publish(cloud);
  odom_pub_->publish(odom);
}

}  // namespace steam_icp
