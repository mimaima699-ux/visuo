#include <franka_example_controllers/tactile_press_controller.h>
#include <franka_example_controllers/pseudo_inversion.h>
#include <algorithm>
#include <cmath>
#include <pluginlib/class_list_macros.h>

namespace franka_example_controllers {
namespace {
constexpr double kTravel = 0.003;             // Equilibrium offset, metres.
constexpr double kActualTravel = 0.004;       // Measured displacement envelope.
constexpr double kTargetSpeed = 0.0005;       // m/s, limited inside real-time loop.
constexpr double kHeartbeat = 0.35;
constexpr double kStiffness = 200.0;          // N/m, not a force-controlled servo.
constexpr double kRotationStiffness = 10.0;  // Nm/rad.
}

bool TactilePressController::init(hardware_interface::RobotHW* hw, ros::NodeHandle& nh) {
  std::string arm;
  std::vector<std::string> names;
  if (!nh.getParam("arm_id", arm) || !nh.getParam("joint_names", names) || names.size() != 7) {
    return false;
  }
  auto* state = hw->get<franka_hw::FrankaStateInterface>();
  auto* model = hw->get<franka_hw::FrankaModelInterface>();
  auto* effort = hw->get<hardware_interface::EffortJointInterface>();
  if (!state || !model || !effort) return false;
  try {
    state_ = std::make_unique<franka_hw::FrankaStateHandle>(state->getHandle(arm + "_robot"));
    model_ = std::make_unique<franka_hw::FrankaModelHandle>(model->getHandle(arm + "_model"));
    for (const auto& name : names) joints_.push_back(effort->getHandle(name));
  } catch (const hardware_interface::HardwareInterfaceException& e) {
    ROS_ERROR_STREAM(e.what());
    return false;
  }
  subscriber_ = nh.subscribe("equilibrium_pose", 1, &TactilePressController::command, this,
                            ros::TransportHints().reliable().tcpNoDelay());
  status_ = std::make_unique<realtime_tools::RealtimePublisher<std_msgs::Int32>>(nh, "trip", 1);
  return true;
}

void TactilePressController::command(const geometry_msgs::PoseStampedConstPtr& msg) {
  Target value;
  value.position << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
  value.orientation.coeffs() << msg->pose.orientation.x, msg->pose.orientation.y,
      msg->pose.orientation.z, msg->pose.orientation.w;
  value.valid = value.position.allFinite() && value.orientation.coeffs().allFinite() &&
      std::abs(value.orientation.norm() - 1.0) < 0.001;
  value.received = ros::SteadyTime::now().toSec();
  target_.writeFromNonRT(value);
}

void TactilePressController::starting(const ros::Time&) {
  const auto state = state_->getRobotState();
  const Eigen::Affine3d pose(Eigen::Matrix4d::Map(state.O_T_EE.data()));
  anchor_ = desired_ = trip_position_ = pose.translation();
  orientation_ = trip_orientation_ = Eigen::Quaterniond(pose.rotation());
  q_anchor_ = Eigen::Map<const Eigen::Matrix<double, 7, 1>>(state.q.data());
  wrench_anchor_ = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(state.O_F_ext_hat_K.data());
  started_ = ros::SteadyTime::now().toSec();
  trip_ = 0;
  counter_ = 0;
  first_update_ = true;
  Target initial;
  target_.initRT(initial);
}

void TactilePressController::update(const ros::Time&, const ros::Duration& period) {
  const auto state = state_->getRobotState();
  const auto jacobian_data = model_->getZeroJacobian(franka::Frame::kEndEffector);
  const auto coriolis_data = model_->getCoriolis();
  const Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_data.data());
  const Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(state.q.data()), dq(state.dq.data()),
      last_torque(state.tau_J_d.data()), coriolis(coriolis_data.data());
  const Eigen::Map<const Eigen::Matrix<double, 6, 1>> wrench(state.O_F_ext_hat_K.data());
  const Eigen::Affine3d pose(Eigen::Matrix4d::Map(state.O_T_EE.data()));
  const Eigen::Vector3d position = pose.translation();
  const Eigen::Quaterniond orientation(pose.rotation());
  const double now = ros::SteadyTime::now().toSec();
  const double dt = period.toSec();
  // libfranka deliberately supplies zero duration on the first control callback.
  // Preserve the preceding command for this bootstrap callback only; subsequent
  // zero/invalid periods still latch the timing protection below.
  const bool bootstrap = first_update_;
  first_update_ = false;
  if (bootstrap && dt == 0.0 && last_torque.allFinite()) {
    for (int i = 0; i < 7; ++i) joints_[i].setCommand(last_torque[i]);
    if (status_->trylock()) {
      status_->msg_.data = trip_;
      status_->unlockAndPublish();
    }
    return;
  }
  const Target target = *target_.readFromRT();
  int reason = 0;
  if (!std::isfinite(dt) || dt <= 0 || dt > 0.01 || !q.allFinite() || !dq.allFinite() ||
      !wrench.allFinite() || !position.allFinite()) reason = 6;
  else if ((now-started_ > kHeartbeat && (!target.valid || now-target.received > kHeartbeat)) ||
           (target.received > started_ && !target.valid)) reason = 1;
  else if (wrench.head<3>().norm() > 8.0 || (wrench-wrench_anchor_).head<3>().norm() > 3.0 ||
           wrench.tail<3>().norm() > 3.0) reason = 2;
  else if ((position-anchor_).norm() > kActualTravel || (q-q_anchor_).cwiseAbs().maxCoeff() > 0.03)
    reason = 3;
  else if (dq.cwiseAbs().maxCoeff() > 0.08 || (jacobian*dq).head<3>().norm() > 0.005)
    reason = 4;
  else if (orientation_.angularDistance(orientation) > 0.035) reason = 5;
  else if (target.valid && ((target.position-anchor_).norm() > kTravel+1e-8 ||
                            orientation_.angularDistance(target.orientation) > 0.001)) reason = 7;
  else if (now-started_ > 60.0) reason = 8;
  if (!trip_ && reason) {
    trip_ = reason;
    trip_position_ = position;
    trip_orientation_ = orientation;
  }
  if (trip_) {
    desired_ = trip_position_;
  } else if (target.valid) {
    const Eigen::Vector3d delta = target.position-desired_;
    const double step = kTargetSpeed*std::max(0.0, dt);
    if (delta.norm() <= step) desired_ = target.position;
    else desired_ += step*delta.normalized();
  }
  Eigen::Matrix<double, 6, 1> error;
  error.head<3>() = position-desired_;
  Eigen::Quaterniond measured = orientation;
  const Eigen::Quaterniond reference = trip_ ? trip_orientation_ : orientation_;
  if (reference.coeffs().dot(measured.coeffs()) < 0) measured.coeffs() *= -1;
  const Eigen::Quaterniond difference(measured.inverse()*reference);
  error.tail<3>() = -pose.rotation()*difference.vec();
  const Eigen::Matrix<double, 6, 1> velocity = jacobian*dq;
  Eigen::Matrix<double, 6, 1> task;
  task.head<3>() = -kStiffness*error.head<3>() - 2*std::sqrt(kStiffness)*velocity.head<3>();
  task.tail<3>() = -kRotationStiffness*error.tail<3>() -
      2*std::sqrt(kRotationStiffness)*velocity.tail<3>();
  if (task.head<3>().norm() > 2.0) task.head<3>() *= 2.0/task.head<3>().norm();
  if (task.tail<3>().norm() > 0.5) task.tail<3>() *= 0.5/task.tail<3>().norm();
  Eigen::MatrixXd inverse;
  pseudoInverse(jacobian.transpose(), inverse);
  const Eigen::Matrix<double, 7, 1> null_torque =
      (Eigen::Matrix<double, 7, 7>::Identity()-jacobian.transpose()*inverse)*
      ((q_anchor_-q)-2.0*dq);
  const Eigen::Matrix<double, 7, 1> desired_torque = jacobian.transpose()*task+null_torque+coriolis;
  if (!desired_torque.allFinite()) {
    if (!trip_) trip_ = 6;
    for (int i = 0; i < 7; ++i) joints_[i].setCommand(std::isfinite(last_torque[i]) ? last_torque[i] : 0.0);
    if (status_->trylock()) {
      status_->msg_.data = trip_;
      status_->unlockAndPublish();
    }
    return;
  }
  const double rate_step = 100.0*std::max(0.0, std::min(dt, 0.002));
  for (int i = 0; i < 7; ++i) {
    const double delta = desired_torque[i]-last_torque[i];
    joints_[i].setCommand(last_torque[i]+std::max(-rate_step, std::min(rate_step, delta)));
  }
  if (++counter_ % 10 == 0 && status_->trylock()) {
    status_->msg_.data = trip_;
    status_->unlockAndPublish();
  }
}
}  // namespace franka_example_controllers

PLUGINLIB_EXPORT_CLASS(franka_example_controllers::TactilePressController,
                       controller_interface::ControllerBase)
