// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <franka_example_controllers/dual_arm_joint_impedance_tracking_controller.h>
#include <franka_example_controllers/FrictionTorque.h>
#include <cmath>
#include <memory>
#include <controller_interface/controller_base.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>
#include <franka/robot_state.h>

namespace franka_example_controllers {

bool DualArmJointImpedanceTrackingController::initArm(hardware_interface::RobotHW* robot_hw,
                                                      const std::string& arm_id,
                                                      ros::NodeHandle& node_handle) {
  franka_example_controllers::FrankaDataContainer arm_data;
  arm_data.arm_id = arm_id;
  // initialize ros node
  if (arm_id == "panda_1") {
    arm_data.sub_equilibrium_config_ = node_handle.subscribe(
        "panda_1_equilibrium_config", 20,
        &DualArmJointImpedanceTrackingController::equilibriumConfigPanda1Callback, this,
        ros::TransportHints().reliable().tcpNoDelay());
    arm_data.sub_ext_force_sig_ =
        node_handle.subscribe("panda_1_ext_force_sig", 20,
                              &DualArmJointImpedanceTrackingController::extForceSigPanda1Callback,
                              this, ros::TransportHints().reliable().tcpNoDelay());
  } else if (arm_id == "panda_2") {
    arm_data.sub_equilibrium_config_ = node_handle.subscribe(
        "panda_2_equilibrium_config", 20,
        &DualArmJointImpedanceTrackingController::equilibriumConfigPanda2Callback, this,
        ros::TransportHints().reliable().tcpNoDelay());
    arm_data.sub_ext_force_sig_ =
        node_handle.subscribe("panda_2_ext_force_sig", 20,
                              &DualArmJointImpedanceTrackingController::extForceSigPanda2Callback,
                              this, ros::TransportHints().reliable().tcpNoDelay());
  }

  int vel_method_init = 1;
  node_handle.getParam(arm_id + "/vel_mode", vel_method_init);
  arm_data.vel_method =
      (franka_example_controllers::FrankaDataContainer::VelMethod)vel_method_init;

  if (!node_handle.getParam(arm_id + "/vel_max", arm_data.vel_max_)) {
    ROS_INFO_STREAM("DualArmJointImpedanceTrackingControllerVelocity: No parameter vel_max, defaulting to: "
                    << arm_data.vel_max_);
  }
  if (!node_handle.getParam(arm_id + "/acceleration_time", arm_data.acceleration_time_)) {
    ROS_INFO_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: No parameter acceleration_time, defaulting to: "
        << arm_data.acceleration_time_);
  }

  std::vector<std::string> joint_names;
  if (!node_handle.getParam(arm_id + "/joint_names", joint_names) || joint_names.size() != 7) {
    ROS_ERROR(
        "DualArmJointImpedanceTrackingControllerVelocity: Invalid or no joint_names parameters provided, aborting controller init!");
    return false;
  }

  if (!node_handle.getParam(arm_id + "/k_gains", arm_data.k_gains_) ||
      arm_data.k_gains_.size() != 7) {
    ROS_ERROR(
        "DualArmJointImpedanceTrackingControllerVelocity:  Invalid or no k_gain parameters provided, aborting controller init!");
    return false;
  }

  if (!node_handle.getParam(arm_id + "/d_gains", arm_data.d_gains_) ||
      arm_data.d_gains_.size() != 7) {
    ROS_ERROR(
        "DualArmJointImpedanceTrackingControllerVelocity:  Invalid or no d_gain parameters provided, aborting controller init!");
    return false;
  }

  arm_data.publish_rate = 40;
  if (!node_handle.getParam(arm_id + "/publish_rate", arm_data.publish_rate)) {
    ROS_INFO_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: publish_rate not found. Defaulting to "
        << arm_data.publish_rate);
  }
  arm_data.rate_trigger_ = franka_hw::TriggerRate(arm_data.publish_rate);

  if (!node_handle.getParam(arm_id + "/coriolis_factor", arm_data.coriolis_factor_)) {
    ROS_INFO_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: coriolis_factor not found. Defaulting to "
        << arm_data.coriolis_factor_);
  }

  auto* model_interface = robot_hw->get<franka_hw::FrankaModelInterface>();
  if (model_interface == nullptr) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Error getting model interface from hardware");
    return false;
  }
  try {
    arm_data.model_handle_ = std::make_unique<franka_hw::FrankaModelHandle>(
        model_interface->getHandle(arm_id + "_model"));
  } catch (hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Exception getting model handle from interface: "
        << ex.what());
    return false;
  }

  auto* state_interface = robot_hw->get<franka_hw::FrankaStateInterface>();
  if (state_interface == nullptr) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Error getting state interface from hardware");
    return false;
  }
  try {
    arm_data.state_handle_ = std::make_unique<franka_hw::FrankaStateHandle>(
        state_interface->getHandle(arm_id + "_robot"));
  } catch (hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Exception getting state handle from interface: "
        << ex.what());
    return false;
  }

  auto* effort_joint_interface = robot_hw->get<hardware_interface::EffortJointInterface>();
  if (effort_joint_interface == nullptr) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Error getting effort joint interface from hardware");
    return false;
  }
  for (size_t i = 0; i < 7; ++i) {
    try {
      arm_data.joint_effort_handles_.push_back(effort_joint_interface->getHandle(joint_names[i]));
    } catch (const hardware_interface::HardwareInterfaceException& ex) {
      ROS_ERROR_STREAM(
          "DualArmJointImpedanceTrackingControllerVelocity: Exception getting joint handles: " << ex.what());
      return false;
    }
  }

  arm_data.q_d_.setZero();
  arm_data.q_d_target_.setZero();
  arm_data.q_dot_d_.setZero();
  arm_data.q_dot_d_target_.setZero();

  arm_data.ext_force_applied_ = false;
  arm_data.collision_detected = false;

  arms_data_.emplace(std::make_pair(arm_id, std::move(arm_data)));
  return true;
}

bool DualArmJointImpedanceTrackingController::init(hardware_interface::RobotHW* robot_hw,
                                                   ros::NodeHandle& node_handle) {
  if (!node_handle.getParam("panda_1/arm_id", left_arm_id_)) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Could not read parameter left_arm_id_");
    return false;
  }
  if (!node_handle.getParam("panda_2/arm_id", right_arm_id_)) {
    ROS_ERROR_STREAM(
        "DualArmJointImpedanceTrackingControllerVelocity: Could not read parameter right_arm_id_");
    return false;
  }

  if (!initArm(robot_hw, left_arm_id_, node_handle)) {
    return false;
  }
  if (!initArm(robot_hw, right_arm_id_, node_handle)) {
    return false;
  }

  return true;
}

void DualArmJointImpedanceTrackingController::startingArm(FrankaDataContainer& arm_data) {
  franka::RobotState initial_state = arm_data.state_handle_->getRobotState();
  std::array<double, 49> mass_array = arm_data.model_handle_->getMass();
  std::array<double, 7> gravity_array = arm_data.model_handle_->getGravity();
  Eigen::Map<Eigen::Matrix<double, 7, 1>> q_initial(initial_state.q.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> dq_initial(initial_state.dq.data());
  arm_data.q_d_target_ = q_initial;
  arm_data.q_d_ = q_initial;
  arm_data.q_dot_d_ = dq_initial;
  arm_data.q_dot_d_target_ = dq_initial;
  for (size_t i = 0; i < 7; ++i) {
    arm_data.last_tau_d_[i] = gravity_array[i];
    arm_data.tau_J_applied[i] = 0;
  }
}

void DualArmJointImpedanceTrackingController::starting(const ros::Time& /*time*/) {
  for (auto& arm_data : arms_data_) {
    startingArm(arm_data.second);
  }
}

void DualArmJointImpedanceTrackingController::updateArm(FrankaDataContainer& arm_data) {
  arm_data.collision_detected = false;
  if (arm_data.ext_force_applied_) {
    arm_data.tau_ext = {-10, 0, 0, 10, 0, 0, 2};
  } else {
    arm_data.tau_ext = {0, 0, 0, 0, 0, 0, 0};
  }
  franka::RobotState robot_state = arm_data.state_handle_->getRobotState();
  std::array<double, 49> mass_array = arm_data.model_handle_->getMass();
  std::array<double, 7> coriolis_array = arm_data.model_handle_->getCoriolis();
  std::array<double, 7> gravity_array = arm_data.model_handle_->getGravity();
  Eigen::Map<Eigen::Matrix<double, 7, 7>> mass(mass_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> gravity(gravity_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> coriolis(coriolis_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> q(robot_state.q.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> dq(robot_state.dq.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> tau_J_d(robot_state.tau_J_d.data());
  Eigen::Matrix<double, 7, 1> tau_friction = Friction(dq);
  std::array<double, 7> tau_d_calculated;
  std::array<double, 7> tau_d_saturated;
  for (size_t i = 0; i < 7; ++i) {
    tau_d_calculated[i] = arm_data.coriolis_factor_ * coriolis[i] +
                          arm_data.k_gains_[i] * (arm_data.q_d_[i] - q[i]) +
                          arm_data.d_gains_[i] * (arm_data.q_dot_d_[i] - dq[i]);
  }
  std::array<double, 7> tau_J_applied_array;
  for (int i = 0; i < 7; i++)
    tau_J_applied_array[i] = arm_data.tau_J_applied[i];
  tau_d_saturated = saturateTorqueRate(arm_data, tau_d_calculated, tau_J_applied_array);
  for (size_t i = 0; i < 7; ++i) {
    tau_d_saturated[i] = tau_d_saturated[i] + arm_data.tau_ext[i];
    arm_data.joint_effort_handles_[i].setCommand(tau_d_saturated[i]);
  }
  for (size_t i = 0; i < 7; ++i) {
    arm_data.last_tau_d_[i] = tau_d_saturated[i] + gravity_array[i];
    arm_data.tau_J_applied[i] = tau_d_saturated[i] - arm_data.tau_ext[i];
  }
  arm_data.q_d_ = arm_data.filter_params_ * arm_data.q_d_target_ +
                  (1.0 - arm_data.filter_params_) * arm_data.q_d_;
  arm_data.q_dot_d_ = arm_data.filter_params_ * arm_data.q_dot_d_target_ +
                      (1.0 - arm_data.filter_params_) * arm_data.q_dot_d_;
}

void DualArmJointImpedanceTrackingController::update(const ros::Time& /*time*/,
                                                     const ros::Duration& period) {
  for (auto& arm_data : arms_data_) {
    updateArm(arm_data.second);
  }
}

std::array<double, 7> DualArmJointImpedanceTrackingController::saturateTorqueRate(
    const FrankaDataContainer& arm_data,
    const std::array<double, 7>& tau_d_calculated,
    const std::array<double, 7>& tau_J_d) {
  std::array<double, 7> tau_d_saturated{};
  for (size_t i = 0; i < 7; i++) {
    double difference = tau_d_calculated[i] - tau_J_d[i];
    tau_d_saturated[i] =
        tau_J_d[i] + std::max(std::min(difference, arm_data.kDeltaTauMax), -arm_data.kDeltaTauMax);
  }
  return tau_d_saturated;
}

void DualArmJointImpedanceTrackingController::equilibriumConfigPanda1Callback(
    const trajectory_msgs::JointTrajectoryPointConstPtr& msg) {
  for (int i = 0; i < 7; i++) {
    arms_data_.at(left_arm_id_).q_d_target_[i] = msg->positions[i];
    arms_data_.at(left_arm_id_).q_dot_d_target_[i] = msg->velocities[i];
  }
}
void DualArmJointImpedanceTrackingController::equilibriumConfigPanda2Callback(
    const trajectory_msgs::JointTrajectoryPointConstPtr& msg) {
  for (int i = 0; i < 7; i++) {
    arms_data_.at(right_arm_id_).q_d_target_[i] = msg->positions[i];
    arms_data_.at(right_arm_id_).q_dot_d_target_[i] = msg->velocities[i];
  }
}
void DualArmJointImpedanceTrackingController::extForceSigPanda1Callback(
    const franka_msgs::ExtForceSig& msg) {
  for (int i = 0; i < 7; i++) {
    arms_data_.at(left_arm_id_).ext_force_applied_ = msg.ext_force_sig;
  }
}
void DualArmJointImpedanceTrackingController::extForceSigPanda2Callback(
    const franka_msgs::ExtForceSig& msg) {
  for (int i = 0; i < 7; i++) {
    arms_data_.at(right_arm_id_).ext_force_applied_ = msg.ext_force_sig;
  }
}

}  // namespace franka_example_controllers

PLUGINLIB_EXPORT_CLASS(franka_example_controllers::DualArmJointImpedanceTrackingController,
                       controller_interface::ControllerBase)
