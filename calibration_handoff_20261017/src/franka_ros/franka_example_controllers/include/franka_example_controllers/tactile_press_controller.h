#pragma once

#include <memory>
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

namespace franka_example_controllers {

// Dedicated bounded Cartesian spring probe. Trips latch until controller restart.
class TactilePressController : public controller_interface::MultiInterfaceController<
    franka_hw::FrankaModelInterface, hardware_interface::EffortJointInterface,
    franka_hw::FrankaStateInterface> {
 public:
  bool init(hardware_interface::RobotHW*, ros::NodeHandle&) override;
  void starting(const ros::Time&) override;
  void update(const ros::Time&, const ros::Duration&) override;

 private:
  struct Target {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    double received{0.0};
    bool valid{false};
  };
  void command(const geometry_msgs::PoseStampedConstPtr&);
  std::unique_ptr<franka_hw::FrankaStateHandle> state_;
  std::unique_ptr<franka_hw::FrankaModelHandle> model_;
  std::vector<hardware_interface::JointHandle> joints_;
  realtime_tools::RealtimeBuffer<Target> target_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::Int32>> status_;
  ros::Subscriber subscriber_;
  Eigen::Vector3d anchor_, desired_, trip_position_;
  Eigen::Quaterniond orientation_, trip_orientation_;
  Eigen::Matrix<double, 7, 1> q_anchor_;
  Eigen::Matrix<double, 6, 1> wrench_anchor_;
  double started_{0.0};
  int trip_{0};
  unsigned int counter_{0};
  bool first_update_{false};
};
}  // namespace franka_example_controllers
