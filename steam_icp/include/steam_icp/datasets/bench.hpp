#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/empty.hpp"

#include "steam_icp/dataset.hpp"
#include "steam_icp/odometry.hpp"

namespace steam_icp {

// The LIO bench's dataset: a lock-step feed over ROS 2 topics instead of files.
//   in:  /bench/imu (sensor_msgs/Imu), /bench/scan (PointCloud2: float32 x y z, float64 `timestamp`, the absolute
//        time of each point in s), /bench/end (std_msgs/Empty, after the last message)
//   out: /bench/odom (nav_msgs/Odometry) and /bench/cloud (PointCloud2, float32 x y z), per scan, stamped at the
//        scan's last point: the pose of the robot frame (the IMU's) in the map frame, and the deskewed scan in it.
// A scan is handed to the odometry once the IMU has reached its last point, so it gets exactly the input up to it.
class BenchSequence : public Sequence {
 public:
  BenchSequence(const Options &options);
  ~BenchSequence();

  int currFrame() const override { return curr_frame_; }
  int numFrames() const override { return curr_frame_; }
  bool hasNext() const override;  // blocks until a scan arrives or the end does
  DataFrame next() override;

  void save(const std::string & /* path */, const Trajectory & /* trajectory */) const override {}

  // Publishes the answer to the scan last returned by next(). T_sr: the odometry's option, the robot frame
  // in the sensor's.
  void publish(const Odometry::RegistrationSummary &summary, const Eigen::Matrix4d &T_sr);

 private:
  struct RawScan {
    std::vector<Eigen::Vector3d> points;
    std::vector<double> times;  // absolute, s
  };
  struct RawImu {
    double time;  // absolute, s
    Eigen::Vector3d ang_vel;
    Eigen::Vector3d lin_acc;
  };

  void onImu(const sensor_msgs::msg::Imu &msg);
  void onScan(const sensor_msgs::msg::PointCloud2 &msg);

  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  std::thread spinner_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr end_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;

  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  std::deque<RawScan> scans_;
  std::deque<RawImu> imu_;
  bool end_ = false;

  int curr_frame_ = 0;
  bool have_ref_ = false;
  double t_ref_ = 0.0;  // the odometry's time origin (absolute s): its times stay small
  // the last frame returned: its points (sensor frame), its last point's time, and the previous scan's end pose
  std::vector<Point3D> last_points_;
  double last_tmax_ = 0.0;
  Eigen::Matrix4d prev_T_ms_ = Eigen::Matrix4d::Identity();
  bool have_prev_ = false;
};

class BenchDataset : public Dataset {
 public:
  BenchDataset(const Options &options) : Dataset(options) {}

  bool hasNext() const override { return !done_; }
  Sequence::Ptr next() override {
    if (done_) return nullptr;
    done_ = true;
    Sequence::Options options(options_);
    options.sequence = "bench";
    return std::make_shared<BenchSequence>(options);
  }

 private:
  bool done_ = false;

  STEAM_ICP_REGISTER_DATASET("Bench", BenchDataset);
};

}  // namespace steam_icp
