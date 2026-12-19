#pragma once

#include <memory>
#include <array>
#include <vector>
#include <Eigen/Dense>
#include <controller_interface/multi_interface_controller.h>
#include <geometry_msgs/PoseStamped.h>
#include <hardware_interface/joint_command_interface.h>
#include <franka_hw/franka_model_interface.h>
#include <franka_hw/franka_state_interface.h>
#include <realtime_tools/realtime_buffer.h>
#include <realtime_tools/realtime_publisher.h>
#include <std_msgs/Int32.h>
#include <std_msgs/Float64MultiArray.h>
#include <franka_example_controllers/tactile_rt_trace.h>
#include <franka_example_controllers/tactile_handoff.h>
#include <franka_example_controllers/tactile_static_hold.h>
#include <franka_example_controllers/tactile_windowed_speed.h>

namespace franka_example_controllers {

// Dedicated bounded Cartesian spring probe. Trips latch until controller restart.
class TactilePressController : public controller_interface::MultiInterfaceController<
    franka_hw::FrankaModelInterface, hardware_interface::EffortJointInterface,
    franka_hw::FrankaStateInterface> {
 public:
  bool init(hardware_interface::RobotHW*, ros::NodeHandle&) override;
  void starting(const ros::Time&) override;
  void stopping(const ros::Time&) override;
  void update(const ros::Time&, const ros::Duration&) override;

 private:
  struct Target {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    double received{0.0};
    bool valid{false};
  };
  void command(const geometry_msgs::PoseStampedConstPtr&);
  void publishStatus();
  std::unique_ptr<franka_hw::FrankaStateHandle> state_;
  std::unique_ptr<franka_hw::FrankaModelHandle> model_;
  std::vector<hardware_interface::JointHandle> joints_;
  realtime_tools::RealtimeBuffer<Target> target_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::Int32>> status_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::Float64MultiArray>> diagnostic_;
  std::array<double, 36> trip_diagnostic_{}, last_active_diagnostic_{};
  bool have_active_frame_{false};
  std::size_t diagnostic_size_{14};
  bool windowed_hold_check_{false};
  HoldProfile hold_profile_{HoldProfile::Standard};
  TactileWindowedSpeed windowed_speed_;
  bool handoff_check_{false};
  TactileHandoff handoff_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::Float64MultiArray>> trace_publisher_;
  TactileRTTrace trace_;
  std::array<double, kTactileTraceHeader> trace_header_{};
  bool trace_sent_{false};
  ros::Subscriber subscriber_;
  Eigen::Vector3d anchor_, desired_, trip_position_;
  Eigen::Quaterniond orientation_, trip_orientation_;
  Eigen::Matrix<double, 7, 1> q_anchor_;
  Eigen::Matrix<double, 6, 1> wrench_anchor_;
  Eigen::Matrix<double, 6, 1> hold_wrench_{Eigen::Matrix<double, 6, 1>::Zero()};
  double started_{0.0};
  int trip_{0};
  unsigned int counter_{0};
  unsigned int update_count_{0};
  bool first_update_{false};
};
}  // namespace franka_example_controllers
