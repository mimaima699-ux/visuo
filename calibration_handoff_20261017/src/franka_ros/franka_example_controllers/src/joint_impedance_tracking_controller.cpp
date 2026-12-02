// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <franka_example_controllers/joint_impedance_tracking_controller.h>

#include <cmath>
#include <memory>

#include <controller_interface/controller_base.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>

#include <franka/robot_state.h>

namespace franka_example_controllers {

bool JointImpedanceTrackingController::init(hardware_interface::RobotHW* robot_hw,
                                            ros::NodeHandle& node_handle) {
  // initialize ros node
  sub_equilibrium_config_ = node_handle.subscribe(
      "equilibrium_config", 20, &JointImpedanceTrackingController::equilibriumConfigCallback, this,
      ros::TransportHints().reliable().tcpNoDelay());
  sub_ext_force_sig_ = node_handle.subscribe("ext_force_sig", 20,
                                             &JointImpedanceTrackingController::extForceSigCallback,
                                             this, ros::TransportHints().reliable().tcpNoDelay());
  pub_collision_detection_ =
      node_handle.advertise<franka_msgs::collision>("collision_detection_indicatior", 1000);
  // method selection
  int vel_method_init = 1;
  node_handle.getParam("vel_mode", vel_method_init);
  vel_method = (VelMethod)vel_method_init;

  // std::string arm_id_;
  if (!node_handle.getParam("arm_id", arm_id_)) {
    ROS_ERROR("JointImpedanceTrackingController: Could not read parameter arm_id_");
    return false;
  }
  ROS_INFO_STREAM("JointImpedanceTrackingController: begin init(): " << arm_id_);

  if (!node_handle.getParam("vel_max", vel_max_)) {
    ROS_INFO_STREAM(
        "JointImpedanceTrackingController: No parameter vel_max, defaulting to: " << vel_max_);
  }
  if (!node_handle.getParam("acceleration_time", acceleration_time_)) {
    ROS_INFO_STREAM(
        "JointImpedanceTrackingController: No parameter acceleration_time, defaulting to: "
        << acceleration_time_);
  }

  std::vector<std::string> joint_names;
  if (!node_handle.getParam("joint_names", joint_names) || joint_names.size() != 7) {
    ROS_ERROR(
        "JointImpedanceTrackingController: Invalid or no joint_names parameters provided, aborting "
        "controller init!");
    return false;
  }

  if (!node_handle.getParam("k_gains", k_gains_) || k_gains_.size() != 7) {
    ROS_ERROR(
        "JointImpedanceTrackingController:  Invalid or no k_gain parameters provided, aborting "
        "controller init!");
    return false;
  }

  if (!node_handle.getParam("d_gains", d_gains_) || d_gains_.size() != 7) {
    ROS_ERROR(
        "JointImpedanceTrackingController:  Invalid or no d_gain parameters provided, aborting "
        "controller init!");
    return false;
  }

  double publish_rate(40.0);
  if (!node_handle.getParam("publish_rate", publish_rate)) {
    ROS_INFO_STREAM("JointImpedanceTrackingController: publish_rate not found. Defaulting to "
                    << publish_rate);
  } else {
    ROS_INFO_STREAM("JointImpedanceTrackingController: publish_rate was found: " << publish_rate);
  }
  rate_trigger_ = franka_hw::TriggerRate(publish_rate);

  if (!node_handle.getParam("coriolis_factor", coriolis_factor_)) {
    ROS_INFO_STREAM("JointImpedanceTrackingController: coriolis_factor not found. Defaulting to "
                    << coriolis_factor_);
  }

  auto* model_interface = robot_hw->get<franka_hw::FrankaModelInterface>();
  if (model_interface == nullptr) {
    ROS_ERROR_STREAM(
        "JointImpedanceTrackingController: Error getting model interface from hardware");
    return false;
  }
  try {
    model_handle_ = std::make_unique<franka_hw::FrankaModelHandle>(
        model_interface->getHandle(arm_id_ + "_model"));
  } catch (hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM(
        "JointImpedanceTrackingController: Exception getting model handle from interface: "
        << ex.what());
    return false;
  }

  auto* state_interface = robot_hw->get<franka_hw::FrankaStateInterface>();
  if (state_interface == nullptr) {
    ROS_ERROR_STREAM(
        "CartesianImpedanceExampleController: Error getting state interface from hardware");
    return false;
  }
  try {
    state_handle_ = std::make_unique<franka_hw::FrankaStateHandle>(
        state_interface->getHandle(arm_id_ + "_robot"));
  } catch (hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM(
        "CartesianImpedanceExampleController: Exception getting state handle from interface: "
        << ex.what());
    return false;
  }

  auto* effort_joint_interface = robot_hw->get<hardware_interface::EffortJointInterface>();
  if (effort_joint_interface == nullptr) {
    ROS_ERROR_STREAM(
        "JointImpedanceTrackingController: Error getting effort joint interface from hardware");
    return false;
  }
  for (size_t i = 0; i < 7; ++i) {
    try {
      joint_effort_handles_.push_back(effort_joint_interface->getHandle(joint_names[i]));
    } catch (const hardware_interface::HardwareInterfaceException& ex) {
      ROS_ERROR_STREAM(
          "JointImpedanceTrackingController: Exception getting joint handles: " << ex.what());
      return false;
    }
  }

  torques_publisher_.init(node_handle, "torque_comparison", 1);

  //  std::fill(dq_filtered_.begin(), dq_filtered_.end(), 0);
  q_d_.setZero();
  q_d_target_.setZero();

  // collision detection
  K_I_ = 50 * Eigen::MatrixXd::Identity(7, 7);
  K_R_ = 1.4 * Eigen::MatrixXd::Identity(7, 7);
  indic_rt.setZero();
  Int_last.setZero();
  f_last.setZero();

  beta_1_ = 2 * band_width * Eigen::MatrixXd::Identity(7, 7);
  beta_2_ = 2 * band_width * Eigen::MatrixXd::Identity(7, 7);
  z1_ESO.setZero();
  z2_ESO.setZero();
  f_ESO_1_last.setZero();
  f_ESO_2_last.setZero();
  Int_ESO_1_last.setZero();
  Int_ESO_2_last.setZero();

  for (int i = 0; i < 7; i++) {
    collision_threshold_[i] = 0.1 * tau_limit[i];  // threshold is set as 10% of max joint torque
  }

  collision_detected = false;
  ext_force_applied_ = false;

  return true;
}

void JointImpedanceTrackingController::starting(const ros::Time& /*time*/) {
  ROS_INFO_STREAM("JointImpedanceTrackingController: begin starting(): ");
  // to initial configuration
  franka::RobotState initial_state = state_handle_->getRobotState();
  // get mass and jacobian
  std::array<double, 49> mass_array = model_handle_->getMass();
  std::array<double, 7> gravity_array = model_handle_->getGravity();
  std::array<double, 42> jacobian_array =
      model_handle_->getZeroJacobian(franka::Frame::kEndEffector);
  // convert to eigen
  Eigen::Map<Eigen::Matrix<double, 7, 7>> mass(mass_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> q_initial(initial_state.q.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> dq_initial(initial_state.dq.data());

  // set equilibrium configuration to initial q
  q_d_target_ = q_initial;
  q_d_ = q_initial;

  // calculate initial generalized momentum
  initial_p = mass * dq_initial;
  mass_last = mass;

  for (size_t i = 0; i < 7; ++i) {
    last_tau_d_[i] = gravity_array[i];
    tau_J_applied[i] = 0;
    //        f_last[i] = gravity_array[i];
  }
}

void JointImpedanceTrackingController::update(const ros::Time& /*time*/,
                                              const ros::Duration& period) {
  // init collision detection
  collision_detected = false;

  // init ext force
  if (ext_force_applied_) {
    tau_ext = {-10, 0, 0, 10, 0, 0, 2};
  } else {
    tau_ext = {0, 0, 0, 0, 0, 0, 0};
  }

  // get state variables

  franka::RobotState robot_state = state_handle_->getRobotState();
  std::array<double, 49> mass_array = model_handle_->getMass();
  std::array<double, 7> coriolis_array = model_handle_->getCoriolis();
  std::array<double, 7> gravity_array = model_handle_->getGravity();

  // Joint states convert to Eigen
  Eigen::Map<Eigen::Matrix<double, 7, 7>> mass(mass_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> gravity(gravity_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> coriolis(coriolis_array.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> q(robot_state.q.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> dq(robot_state.dq.data());
  Eigen::Map<Eigen::Matrix<double, 7, 1>> tau_J_d(  // NOLINT (readability-identifier-naming)
      robot_state.tau_J_d.data());                  // note: without gravity
  Eigen::Map<Eigen::Matrix<double, 7, 1>> tau_ext_hat(
      robot_state.tau_ext_hat_filtered.data());  // external data estimated by franka
  Eigen::Map<Eigen::Matrix<double, 7, 1>> tau_measured(robot_state.tau_J.data());

  Eigen::Matrix<double, 7, 1> tau_friction = Friction(dq);

  // collision detection
  Eigen::Matrix<double, 7, 7> dmass;
  Eigen::Matrix<double, 7, 1> coriolis_trans;
  Eigen::Matrix<double, 7, 1> f;
  Eigen::Matrix<double, 7, 1> Int;

  dmass = (mass - mass_last) * 1000;
  coriolis_trans = dmass * dq - coriolis;
  p_t = mass * dq;

  // -----------    collision detection using momentum observer   ------------- //
  indic_rt = (0.5 * control_period_ * K_I_ + Eigen::MatrixXd::Identity(7, 7)).inverse() * K_I_ *
             (p_t - initial_p - Int_last -
              0.5 * control_period_ * (f_last + tau_J_applied + coriolis_trans + tau_friction));
  f = tau_J_applied + coriolis_trans + indic_rt;
  Int = Int_last + 0.5 * (f + f_last) * control_period_;

  // -----------    collision detection using ESO    -------------------------- //
  Eigen::Matrix<double, 7, 1> R1 =
      Int_ESO_1_last + 0.5 * (f_ESO_1_last + beta_1_ * p_t + tau_J_applied + coriolis_trans);
  Eigen::Matrix<double, 7, 1> R2 = Int_ESO_2_last - 0.5 * beta_2_ * (f_ESO_2_last - p_t);

  z1_ESO = (0.5 * beta_1_ + 0.25 * beta_2_ + Eigen::MatrixXd::Identity(7, 7)).inverse() *
           (R1 + 0.5 * R2);
  z2_ESO = R2 - 0.5 * beta_2_ * z1_ESO;

  Eigen::Matrix<double, 7, 1> f_ESO_1 =
      z2_ESO - beta_1_ * (z1_ESO - p_t) + tau_J_applied + coriolis_trans;
  Eigen::Matrix<double, 7, 1> f_ESO_2 = z1_ESO - p_t;
  Int_ESO_1_last = Int_ESO_1_last + (f_ESO_1_last + f_ESO_1) / 2;
  Int_ESO_2_last = Int_ESO_2_last - beta_2_ * (f_ESO_2_last + f_ESO_2) / 2;
  f_ESO_1_last = f_ESO_1;
  f_ESO_2_last = f_ESO_2;

  for (int i = 0; i < 7; i++) {
    if (abs(indic_rt[i]) > collision_threshold_[i]) {
      std::cout << i << " : " << indic_rt[i] << std::endl;
      collision_detected = true;
      break;
    }
  }
  // publish for debug  ************************************ //
  franka_msgs::collision collision_rc;
  collision_rc.collision_indicator = indic_rt.norm();
  Eigen::Matrix<double, 7, 1> difference = indic_rt - K_I_ * (p_t - initial_p - Int);

  for (int i = 0; i < 7; i++) {
    collision_rc.rt[i] = indic_rt[i];
    collision_rc.z2_ESO[i] = z2_ESO[i];
    collision_rc.tau_ext_hat[i] = tau_ext_hat[i];
    collision_rc.force_applied = ext_force_applied_;
  }

  pub_collision_detection_.publish(collision_rc);
  // ************************************************************* //

  // compute controls based on position error and velocity error
  std::array<double, 7> tau_d_calculated;
  std::array<double, 7> tau_d_saturated;

  //    if (collision_detected) { // collision reaction
  //        Eigen::Matrix<double, 7, 1> tau_react;
  //        tau_react = K_R_ * indic_rt;
  //        for (size_t i = 0; i < 7; ++i) {
  //            tau_d_calculated[i] = coriolis_factor_ * coriolis[i] + tau_react[i];
  //        }
  //        tau_d_saturated = saturateTorqueRate(tau_d_calculated, robot_state.tau_J_d);
  //    } else{                   // normal impedance control
  for (size_t i = 0; i < 7; ++i) {
    tau_d_calculated[i] =
        coriolis_factor_ * coriolis[i] + k_gains_[i] * (q_d_[i] - q[i]) + d_gains_[i] * (-dq[i]);
  }
  // Maximum torque difference with a sampling rate of 1 kHz. The maximum torque rate is
  // 1000 * (1 / sampling_time).
  //    tau_d_saturated = saturateTorqueRate(tau_d_calculated, robot_state.tau_J_d);
  std::array<double, 7> tau_J_applied_array;
  for (int i = 0; i < 7; i++)
    tau_J_applied_array[i] = tau_J_applied[i];
  tau_d_saturated = saturateTorqueRate(tau_d_calculated, tau_J_applied_array);
  //    }

  // for debugging ************** //
  for (size_t i = 0; i < 7; ++i) {
    tau_d_saturated[i] = tau_d_saturated[i] + tau_ext[i];
    joint_effort_handles_[i].setCommand(tau_d_saturated[i]);
  }
  // std::string arm_id_ = "xxx";

  // std::cout << arm_id_ << " Controller-tau_J_applied: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << tau_J_applied[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << arm_id_ << " Controller-tau_d_calculated: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << tau_d_calculated[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << arm_id_ << " Controller-tau_d_saturated: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << tau_d_saturated[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << arm_id_ << " Controller-last_tau_d_: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << last_tau_d_[i] << " ";
  // }
  // std::cout << std::endl;

  if (rate_trigger_() && torques_publisher_.trylock()) {
    // ros::Time time_now = ros::Time::now();
    // std::cout << time_now.toSec() << " second" << std::endl;
    std::array<double, 7> tau_j = robot_state.tau_J;
    std::array<double, 7> tau_error;
    double error_rms(0.0);
    for (size_t i = 0; i < 7; ++i) {
      tau_error[i] = last_tau_d_[i] - tau_j[i];
      error_rms += std::sqrt(std::pow(tau_error[i], 2.0)) / 7.0;
    }
    torques_publisher_.msg_.root_mean_square_error = error_rms;
    for (size_t i = 0; i < 7; ++i) {
      torques_publisher_.msg_.tau_commanded[i] = last_tau_d_[i];
      torques_publisher_.msg_.tau_error[i] = tau_error[i];
      torques_publisher_.msg_.tau_measured[i] = tau_j[i];
    }
    torques_publisher_.unlockAndPublish();

    // if (arm_id_ == "panda_1") {
    //   std::cout << arm_id_ << " Controller-q: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << q[i] << " ";
    //   }
    //   std::cout << std::endl;

    //   std::cout << arm_id_ << " Controller-q_d_: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << q_d_[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-q_d_target_: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << q_d_target_[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-dq: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << dq[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-tau_d_saturated: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << tau_d_saturated[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-tau_j: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << tau_j[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-last_tau_d_: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << last_tau_d_[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-tau_error: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << tau_error[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << arm_id_ << " Controller-tau_J_applied: ";
    //   for (size_t i = 0; i < 7; i++) {
    //     std::cout << tau_J_applied[i] << " ";
    //   }
    //   std::cout << std::endl;
    //   std::cout << "*********************************************" << endl;
    // }
  }
  // for recording
  for (size_t i = 0; i < 7; ++i) {
    last_tau_d_[i] = tau_d_saturated[i] + gravity_array[i];
    tau_J_applied[i] = tau_d_saturated[i] - tau_ext[i];
  }
  // std::cout << arm_id_ << " Controller-gravity_array: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << gravity_array[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << arm_id_ << " Controller-last_tau_d_next: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << last_tau_d_[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << arm_id_ << " Controller-tau_J_applied_next: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << tau_J_applied[i] << " ";
  // }
  // std::cout << std::endl;

  // update parameters changed online either through dynamic reconfigure or through the interactive
  // target by filtering

  // std::cout << arm_id_ << " Controller-q_d_: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << q_d_[i] << " ";
  // }
  // std::cout << std::endl;

  q_d_ = filter_params_ * q_d_target_ + (1.0 - filter_params_) * q_d_;

  // std::cout << arm_id_ << " Controller-q_d_filter: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << q_d_[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << arm_id_ << " Controller-q_d_target_: ";
  // for (size_t i = 0; i < 7; i++)
  // {
  //   std::cout << q_d_target_[i] << " ";
  // }
  // std::cout << std::endl;
  // std::cout << "*********************************************"<< endl;

  mass_last = mass;
  f_last = f;
  Int_last = Int;
}

std::array<double, 7> JointImpedanceTrackingController::saturateTorqueRate(
    const std::array<double, 7>& tau_d_calculated,
    const std::array<double, 7>& tau_J_d) {  // NOLINT (readability-identifier-naming)
  std::array<double, 7> tau_d_saturated{};
  for (size_t i = 0; i < 7; i++) {
    double difference = tau_d_calculated[i] - tau_J_d[i];
    tau_d_saturated[i] = tau_J_d[i] + std::max(std::min(difference, kDeltaTauMax), -kDeltaTauMax);
  }
  return tau_d_saturated;
}

void JointImpedanceTrackingController::equilibriumConfigCallback(
    const trajectory_msgs::JointTrajectoryPoint& msg) {
  for (int i = 0; i < 7; i++) {
    q_d_target_[i] = msg.positions[i];
  }
}

void JointImpedanceTrackingController::extForceSigCallback(const franka_msgs::ExtForceSig& msg) {
  for (int i = 0; i < 7; i++) {
    ext_force_applied_ = msg.ext_force_sig;
  }
}

}  // namespace franka_example_controllers

PLUGINLIB_EXPORT_CLASS(franka_example_controllers::JointImpedanceTrackingController,
                       controller_interface::ControllerBase)
