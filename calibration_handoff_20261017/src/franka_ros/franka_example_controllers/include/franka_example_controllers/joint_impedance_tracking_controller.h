// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <controller_interface/multi_interface_controller.h>
#include <franka_msgs/ExtForceSig.h>
#include <franka_msgs/JointConfig.h>
#include <franka_msgs/collision.h>
#include <geometry_msgs/Pose.h>
#include <hardware_interface/joint_command_interface.h>
#include <hardware_interface/robot_hw.h>
#include <realtime_tools/realtime_publisher.h>
#include <ros/node_handle.h>
#include <ros/time.h>
#include <std_msgs/Float64MultiArray.h>
#include "trajectory_msgs/JointTrajectory.h"

#include <franka_example_controllers/JointTorqueComparison.h>
#include <franka_hw/franka_cartesian_command_interface.h>
#include <franka_hw/franka_model_interface.h>
#include <franka_hw/trigger_rate.h>
#include <Eigen/Dense>

#include <franka_example_controllers/FrictionTorque.h>

namespace franka_example_controllers {

class JointImpedanceTrackingController : public controller_interface::MultiInterfaceController<
                                             franka_hw::FrankaModelInterface,
                                             hardware_interface::EffortJointInterface,
                                             franka_hw::FrankaStateInterface> {
 public:
  bool init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& node_handle) override;
  void starting(const ros::Time&) override;
  void update(const ros::Time&, const ros::Duration& period) override;

 private:
  // Saturation
  std::string arm_id_{"panda"};
  std::array<double, 7> saturateTorqueRate(
      const std::array<double, 7>& tau_d_calculated,
      const std::array<double, 7>& tau_J_d);  // NOLINT (readability-identifier-naming)

  std::unique_ptr<franka_hw::FrankaModelHandle> model_handle_;
  std::vector<hardware_interface::JointHandle> joint_effort_handles_;
  std::unique_ptr<franka_hw::FrankaStateHandle> state_handle_;

  ros::Subscriber sub_equilibrium_config_;
  ros::Subscriber sub_ext_force_sig_;

  ros::Publisher pub_collision_detection_;
  bool ext_force_applied_;
  double filter_params_{0.5};
  double control_period_{0.001};
  static constexpr double kDeltaTauMax{1.0};
  double acceleration_time_{2.0};
  double vel_max_{0.05};

  std::vector<double> k_gains_;
  std::vector<double> d_gains_;
  double coriolis_factor_{1.0};
  std::array<double, 7> dq_filtered_;
  std::array<double, 16> initial_pose_;
  Eigen::Matrix<double, 7, 1> q_d_;
  Eigen::Matrix<double, 7, 1> q_d_target_;

  franka_hw::TriggerRate rate_trigger_{1.0};
  std::array<double, 7> last_tau_d_{};
  Eigen::Matrix<double, 7, 1> tau_J_applied;

  realtime_tools::RealtimePublisher<JointTorqueComparison> torques_publisher_;
  void equilibriumConfigCallback(const trajectory_msgs::JointTrajectoryPoint& msg);
  void extForceSigCallback(const franka_msgs::ExtForceSig& msg);
  enum class VelMethod { ConstantVel = 1, TrapezoidVel, CatmullROmVel };

  VelMethod vel_method = VelMethod::ConstantVel;
  std::array<double, 4> catmullRomSpline(const double& tau, const std::array<double, 4>& points);

  // params for collision detection and reaction (using momentum observer)
  Eigen::Matrix<double, 7, 7> K_I_;
  Eigen::Matrix<double, 7, 7> K_R_;
  Eigen::Matrix<double, 7, 1> indic_rt;
  Eigen::Matrix<double, 7, 1> initial_p;
  Eigen::Matrix<double, 7, 1> p_t;  // generalized momentum
  Eigen::Matrix<double, 7, 1> Int_last;
  Eigen::Matrix<double, 7, 1> f_last;
  Eigen::Matrix<double, 7, 7> mass_last;

  // params for collision detection and reaction (using ESO)
  Eigen::Matrix<double, 7, 1> Int_ESO_1_last;
  Eigen::Matrix<double, 7, 1> Int_ESO_2_last;
  Eigen::Matrix<double, 7, 1> f_ESO_1_last;
  Eigen::Matrix<double, 7, 1> f_ESO_2_last;
  Eigen::Matrix<double, 7, 1> z1_ESO;
  Eigen::Matrix<double, 7, 1> z2_ESO;
  double band_width = 200.0;
  Eigen::Matrix<double, 7, 7> beta_1_;
  Eigen::Matrix<double, 7, 7> beta_2_;

  // joint limits
  std::array<double, 7> tau_limit{87, 87, 87, 87, 12, 12, 12};
  std::array<double, 7> collision_threshold_;
  std::array<double, 7> tau_ext{10, 10, 10, 0, 0, 0, -2};
  bool collision_detected;
};

}  // namespace franka_example_controllers
