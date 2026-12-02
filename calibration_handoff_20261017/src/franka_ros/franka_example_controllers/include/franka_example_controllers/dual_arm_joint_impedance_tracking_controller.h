// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <controller_interface/multi_interface_controller.h>
#include <dynamic_reconfigure/server.h>  // add
#include <franka_msgs/ExtForceSig.h>
#include <franka_msgs/JointConfig.h>
#include <franka_msgs/collision.h>
#include <geometry_msgs/Pose.h>
#include <geometry_msgs/PoseStamped.h>  // add
#include <hardware_interface/joint_command_interface.h>
#include <hardware_interface/robot_hw.h>
#include <realtime_tools/realtime_publisher.h>
#include <ros/node_handle.h>
#include <ros/time.h>
#include <std_msgs/Float64MultiArray.h>
#include <trajectory_msgs/JointTrajectory.h>
#include <Eigen/Dense>

#include <franka_example_controllers/JointTorqueComparison.h>
#include <franka_example_controllers/dual_arm_compliance_paramConfig.h>  // add
#include <franka_hw/franka_cartesian_command_interface.h>
#include <franka_hw/franka_model_interface.h>
#include <franka_hw/franka_state_interface.h>  // add
#include <franka_hw/trigger_rate.h>

#include <franka_example_controllers/FrictionTorque.h>

namespace franka_example_controllers {

struct FrankaDataContainer {
  std::unique_ptr<franka_hw::FrankaModelHandle> model_handle_;
  std::vector<hardware_interface::JointHandle> joint_effort_handles_;
  std::unique_ptr<franka_hw::FrankaStateHandle> state_handle_;

  // realtime_tools::RealtimePublisher<JointTorqueComparison> torques_publisher_;
  franka_hw::TriggerRate rate_trigger_{1.0};
  ros::Subscriber sub_equilibrium_config_;
  ros::Subscriber sub_ext_force_sig_;
  // ros::Publisher pub_collision_detection_;

  std::string arm_id = "panda";
  bool ext_force_applied_;
  double filter_params_{0.5};
  double control_period_{0.001};
  static constexpr double kDeltaTauMax{1.0};
  double acceleration_time_{2.0};
  double vel_max_{0.05};
  int publish_rate{40};

  std::vector<double> k_gains_;
  std::vector<double> d_gains_;
  double coriolis_factor_{1.0};
  std::array<double, 7> dq_filtered_;
  Eigen::Matrix<double, 7, 1> q_d_;
  Eigen::Matrix<double, 7, 1> q_d_target_;
  Eigen::Matrix<double, 7, 1> q_dot_d_;
  Eigen::Matrix<double, 7, 1> q_dot_d_target_;

  std::array<double, 7> last_tau_d_{};
  Eigen::Matrix<double, 7, 1> tau_J_applied;

  enum class VelMethod { ConstantVel = 1, TrapezoidVel, CatmullROmVel };
  VelMethod vel_method = VelMethod::ConstantVel;
  double band_width = 200.0;

  // joint limits
  std::array<double, 7> tau_limit{87, 87, 87, 87, 12, 12, 12};
  // std::array<double, 7> collision_threshold_;
  std::array<double, 7> tau_ext{10, 10, 10, 0, 0, 0, -2};
  bool collision_detected;
};

class DualArmJointImpedanceTrackingController
    : public controller_interface::MultiInterfaceController<
          franka_hw::FrankaModelInterface,
          hardware_interface::EffortJointInterface,
          franka_hw::FrankaStateInterface> {
 public:
  bool init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& node_handle) override;
  void starting(const ros::Time&) override;
  void update(const ros::Time&, const ros::Duration& period) override;

 private:
  // Saturation
  std::map<std::string, FrankaDataContainer>
      arms_data_;  ///< Holds all relevant data for both arms.
  std::string left_arm_id_{
      "panda_1"};  ///< Name of the left arm, retrieved from the parameter server.
  std::string right_arm_id_{
      "panda_2"};  ///< Name of the right arm, retrieved from the parameter server.

  std::array<double, 7> saturateTorqueRate(
      const FrankaDataContainer& arm_data,
      const std::array<double, 7>& tau_d_calculated,
      const std::array<double, 7>& tau_J_d);  // NOLINT (readability-identifier-naming)

  void equilibriumConfigPanda1Callback(const trajectory_msgs::JointTrajectoryPointConstPtr& msg);
  void equilibriumConfigPanda2Callback(const trajectory_msgs::JointTrajectoryPointConstPtr& msg);
  void extForceSigPanda1Callback(const franka_msgs::ExtForceSig& msg);
  void extForceSigPanda2Callback(const franka_msgs::ExtForceSig& msg);
  bool initArm(hardware_interface::RobotHW* robot_hw,
               const std::string& arm_id,
               ros::NodeHandle& node_handle);       // 单臂
  void updateArm(FrankaDataContainer& arm_data);    // 单臂
  void startingArm(FrankaDataContainer& arm_data);  // 单臂
};

}  // namespace franka_example_controllers
