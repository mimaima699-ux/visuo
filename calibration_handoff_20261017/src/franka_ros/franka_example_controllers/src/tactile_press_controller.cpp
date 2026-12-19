#include <franka_example_controllers/tactile_press_controller.h>
#include <franka_example_controllers/pseudo_inversion.h>
#include <franka_example_controllers/tactile_numeric_guard.h>
#include <franka_example_controllers/tactile_static_hold.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <pluginlib/class_list_macros.h>

namespace franka_example_controllers {
namespace {
constexpr double kTravel = 0.003;             // Equilibrium offset, metres.
constexpr double kActualTravel = 0.004;       // Measured displacement envelope.
constexpr double kTargetSpeed = 0.0005;       // m/s, limited inside real-time loop.
constexpr double kHeartbeat = 0.35;
constexpr double kStiffness = 200.0;          // N/m, not a force-controlled servo.
void publishHoldCheck(ros::NodeHandle& nh, int code, const HoldCheckDetails& details,
                      const std::array<double, 7>& gravity, const std::vector<double>& measured,
                      HoldProfile profile) {
  const auto limits = holdLimits(profile);
  nh.setParam("hold_review/joint_limit_nm", limits.joint_nm);
  nh.setParam("hold_review/reference_limit_n", limits.reference_n);
  nh.setParam("hold_review/task_limit_n", limits.total_n);
  nh.setParam("hold_review/code", code);
  nh.setParam("hold_review/finite", details.finite);
  // A joint-limit refusal happens before the Cartesian projection. Preserve
  // the model at this exact q even when there is no candidate wrench.
  if (code == 2 || details.finite) {
    nh.setParam("hold_review/gravity_nm", std::vector<double>(gravity.begin(), gravity.end()));
    std::vector<double> delta(7);
    for (std::size_t i=0; i<7; ++i) delta[i] = measured[i] - gravity[i];
    nh.setParam("hold_review/joint_delta_nm", delta);
  }
  if (details.finite) {
    nh.setParam("hold_review/force_n", details.force_n);
    nh.setParam("hold_review/torque_nm", details.torque_nm);
    nh.setParam("hold_review/unexplained_nm", details.unexplained_nm);
    ROS_INFO_STREAM("Tactile hold: force " << details.force_n << "/" << limits.reference_n << " N, torque "
                    << details.torque_nm << "/0.5 Nm, joint residual "
                    << details.unexplained_nm << "/0.3 Nm");
  }
}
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
  bool static_hold = false;
  nh.param("static_hold_enabled", static_hold, false);
  std::string speed_mode;
  nh.param("speed_guard_mode", speed_mode, std::string("instantaneous"));
  if (speed_mode != "instantaneous" && speed_mode != "windowed_hold_check") return false;
  windowed_hold_check_ = speed_mode == "windowed_hold_check";
  if (windowed_hold_check_ && !static_hold) return false;
  bool margin = false;
  nh.param("stationary_margin", margin, false);
  if (margin && !windowed_hold_check_) return false;
  hold_profile_ = margin ? HoldProfile::StationaryMargin : HoldProfile::Standard;
  nh.param("handoff_check", handoff_check_, false);
  if (handoff_check_ && (!margin || !static_hold || !windowed_hold_check_)) return false;
  diagnostic_size_ = handoff_check_ ? 36 : (windowed_hold_check_ ? 22 : 14);
  hold_wrench_.setZero();
  if (static_hold) {
    std::vector<double> q_ref, torque_ref, com_ref, mad, torque_span;
    double m_ee, m_load, m_total, captured, span, q_range;
    int samples = 0;
    bool unloaded = false;
    const std::string key = "hold_reference/";
    const bool configured = nh.getParam(key+"q_rad", q_ref) &&
        nh.getParam(key+"measured_torque_nm", torque_ref) &&
        nh.getParam(key+"F_x_Ctotal_m", com_ref) && nh.getParam(key+"torque_mad_nm", mad) &&
        nh.getParam(key+"torque_span_80_nm", torque_span) &&
        nh.getParam(key+"m_ee_kg", m_ee) && nh.getParam(key+"m_load_kg", m_load) &&
        nh.getParam(key+"m_total_kg", m_total) && nh.getParam(key+"captured_monotonic_s", captured) &&
        nh.getParam(key+"span_s", span) && nh.getParam(key+"q_range_rad", q_range) &&
        nh.getParam(key+"sample_count", samples) && nh.getParam(key+"unloaded", unloaded);
    if (!configured || q_ref.size()!=7 || torque_ref.size()!=7 || com_ref.size()!=3 || mad.size()!=7 ||
        torque_span.size()!=7 ||
        !unloaded || samples < 20 || !std::isfinite(span) || span < .6 || span > 3. ||
        !std::isfinite(q_range) || q_range < 0. || q_range > .0002 || !std::isfinite(captured) ||
        ros::SteadyTime::now().toSec()-captured < 0. || ros::SteadyTime::now().toSec()-captured > 10.) {
      ROS_ERROR("Tactile hold: missing, stale or invalid unloaded stationary reference");
      return false;
    }
    const auto reference_state = state_->getRobotState();
    for (std::size_t i=0; i<7; ++i) {
      if (!std::isfinite(q_ref[i]) || !std::isfinite(mad[i]) || mad[i] < 0. || mad[i] > .15 ||
          !std::isfinite(torque_span[i]) || torque_span[i] < 0. || torque_span[i] > .5 ||
          std::abs(q_ref[i]-reference_state.q[i]) > .0002) {
        ROS_ERROR("Tactile hold: joint reference changed or torque reference unstable");
        return false;
      }
    }
    if (!std::isfinite(m_ee) || !std::isfinite(m_load) || !std::isfinite(m_total) ||
        std::abs(m_ee-reference_state.m_ee) > 1e-6 ||
        std::abs(m_load-reference_state.m_load) > 1e-6 ||
        std::abs(m_total-reference_state.m_total) > 1e-6) {
      ROS_ERROR("Tactile hold: payload configuration changed");
      return false;
    }
    for (std::size_t i=0; i<3; ++i) {
      if (!std::isfinite(com_ref[i]) || std::abs(com_ref[i]-reference_state.F_x_Ctotal[i]) > 1e-6) {
        ROS_ERROR("Tactile hold: center of mass changed");
        return false;
      }
    }
    std::array<double, 7> reference_q;
    std::copy(q_ref.begin(), q_ref.end(), reference_q.begin());
    const auto gravity = model_->getGravity(reference_q, m_total, reference_state.F_x_Ctotal);
    const auto reference_jacobian = model_->getZeroJacobian(franka::Frame::kEndEffector,
        reference_q, reference_state.F_T_EE, reference_state.EE_T_K);
    HoldCheckDetails details;
    const int hold_fault = tactileStaticHold(Eigen::Map<const TactileJacobian>(reference_jacobian.data()),
        Eigen::Map<const TactileJointTorque>(torque_ref.data()),
        Eigen::Map<const TactileJointTorque>(gravity.data()), hold_wrench_, &details, hold_profile_);
    if (hold_fault) {
      publishHoldCheck(nh, hold_fault, details, gravity, torque_ref, hold_profile_);
      ROS_ERROR_STREAM("Tactile hold: reference rejected before activation, reason " << hold_fault);
      return false;
    }
    nh.setParam("accepted_hold_wrench_base", std::vector<double>(hold_wrench_.data(), hold_wrench_.data()+6));
    nh.setParam("hold_reference_gravity_nm", std::vector<double>(gravity.begin(), gravity.end()));
    ROS_INFO_STREAM("Tactile hold: frozen unloaded wrench " << hold_wrench_.transpose());
  }
  nh.setParam("accepted_speed_guard_mode",speed_mode);
  nh.setParam("accepted_stationary_margin", margin);
  nh.setParam("accepted_handoff_check", handoff_check_);
  subscriber_ = nh.subscribe("equilibrium_pose", 1, &TactilePressController::command, this,
                            ros::TransportHints().reliable().tcpNoDelay());
  status_ = std::make_unique<realtime_tools::RealtimePublisher<std_msgs::Int32>>(nh, "trip", 1);
  diagnostic_ = std::make_unique<realtime_tools::RealtimePublisher<std_msgs::Float64MultiArray>>(
      nh, "trip_diagnostic", 1);
  diagnostic_->msg_.data.resize(diagnostic_size_);
  trace_publisher_ = std::make_unique<realtime_tools::RealtimePublisher<std_msgs::Float64MultiArray>>(
      nh, "trip_trace", 1);
  trace_publisher_->msg_.data.resize(kTactileTraceHeader +
                                    kTactileTraceCapacity * kTactileTraceColumns);
  return true;
}

void TactilePressController::publishStatus() {
  if (status_->trylock()) {
    status_->msg_.data = trip_;
    status_->unlockAndPublish();
  }
  if (diagnostic_->trylock()) {
    std::copy_n(trip_diagnostic_.begin(), diagnostic_size_, diagnostic_->msg_.data.begin());
    diagnostic_->unlockAndPublish();
  }
  // Send one preallocated history per fault, after the scalar stop message.
  // trylock never waits for ROS transport; no file I/O or allocation occurs here.
  if ((trip_ || handoff_check_) && trace_.frozen() && !trace_sent_ && trace_publisher_->trylock()) {
    auto& data = trace_publisher_->msg_.data;
    trace_header_[2] = static_cast<double>(trace_.size());
    trace_header_[3] = static_cast<double>(trip_);
    std::copy(trace_header_.begin(), trace_header_.end(), data.begin());
    std::fill(data.begin()+kTactileTraceHeader, data.end(), 0.);
    trace_.copyChronological(data.begin()+kTactileTraceHeader);
    trace_publisher_->unlockAndPublish();
    trace_sent_ = true;
  }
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
  update_count_ = 0;
  // v2 extends the original nine fields with exact speed values/condition and
  // controller start time, so separate trace/status messages can be matched.
  trip_diagnostic_ = {{2., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., started_}};
  windowed_speed_.reset();
  handoff_.reset();
  have_active_frame_ = false;
  if (windowed_hold_check_) {
    trip_diagnostic_[0] = handoff_check_ ? 5. : 3.;
    trip_diagnostic_[14] = kHoldRawSpeedCeiling;
    trip_diagnostic_[17] = kHoldWindowSpeed;
  }
  trace_.reset();
  trace_sent_ = false;
  trace_header_ = {{1., static_cast<double>(kTactileTraceColumns), 0., 0., started_,
      state.m_ee, state.m_load, state.m_total}};
  std::size_t column = 8;
  const auto append = [&](const auto& values) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(values.size()); ++i)
      trace_header_[column++] = values[i];
  };
  append(state.F_x_Ctotal);
  append(q_anchor_);
  append(anchor_);
  append(wrench_anchor_);
  append(model_->getGravity());
  first_update_ = true;
  Target initial;
  target_.initRT(initial);
}

void TactilePressController::stopping(const ros::Time&) {
  // FrankaHW has finished the torque loop. No command is sent from stopping().
  // The initial controller-manager reset also calls stopping(), before
  // the first control update. Never publish that empty trace as an exit.
  if (handoff_check_ && !trip_ && have_active_frame_ && trace_.size()) {
    trip_diagnostic_ = last_active_diagnostic_;
    trace_.freeze();
    publishStatus();
  }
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
  ++update_count_;
  const unsigned int finite_mask = (q.allFinite() ? 1u : 0u) |
      (dq.allFinite() ? 2u : 0u) | (wrench.allFinite() ? 4u : 0u) |
      (position.allFinite() ? 8u : 0u) | (jacobian.allFinite() ? 16u : 0u) |
      (coriolis.allFinite() ? 32u : 0u) |
      (orientation.coeffs().allFinite() ? 64u : 0u) | (last_torque.allFinite() ? 128u : 0u);
  const Target target = *target_.readFromRT();
  const int numeric_fault = tactileNumericFault(dt, bootstrap, finite_mask);
  const double missing = std::numeric_limits<double>::quiet_NaN();
  Eigen::Matrix<double, 6, 1> velocity = Eigen::Matrix<double, 6, 1>::Constant(missing);
  if (!numeric_fault) velocity = jacobian*dq;
  Eigen::Index fastest_joint = 0;
  const double joint_speed = dq.allFinite() ? dq.cwiseAbs().maxCoeff(&fastest_joint) : missing;
  const double tcp_speed = velocity.head<3>().norm();
  HoldSpeedReading speed_reading;
  if (windowed_hold_check_ && !numeric_fault) {
    speed_reading = windowed_speed_.update(dt, {{position.x(),position.y(),position.z()}},
                                          joint_speed,tcp_speed);
  }
  const unsigned int speed_fault = windowed_hold_check_ ? speed_reading.fault_mask :
                                                           tactileSpeedFault(joint_speed,tcp_speed);
  Eigen::Matrix<double, 7, 1> calculated_torque = Eigen::Matrix<double, 7, 1>::Constant(missing);
  Eigen::Matrix<double, 7, 1> sent_torque = last_torque;
  bool calculated = false;
  const auto update_diagnostic = [&](int reason, int detail) {
    trip_diagnostic_ = {{windowed_hold_check_ ? 3. : 2., static_cast<double>(reason),
        static_cast<double>(detail), dt, static_cast<double>(update_count_), now-started_,
        bootstrap ? 1. : 0., static_cast<double>(finite_mask), static_cast<double>(state.robot_mode),
        joint_speed,tcp_speed,static_cast<double>(fastest_joint+1),
        static_cast<double>(speed_fault),started_}};
    if (windowed_hold_check_) {
      trip_diagnostic_[14]=kHoldRawSpeedCeiling;
      trip_diagnostic_[15]=speed_reading.window_speed;
      trip_diagnostic_[16]=speed_reading.window_span;
      trip_diagnostic_[17]=kHoldWindowSpeed;
      trip_diagnostic_[18]=speed_reading.peak_raw;
      trip_diagnostic_[19]=speed_reading.peak_window;
      trip_diagnostic_[20]=static_cast<double>(speed_reading.paused_updates);
      trip_diagnostic_[21]=speed_reading.ready ? 1. : 0.;
      if (handoff_check_) {
        trip_diagnostic_[0] = 5.;
        trip_diagnostic_[22] = handoff_.span();
        trip_diagnostic_[23] = handoff_.band();
        trip_diagnostic_[24] = handoff_.rawAboveLimit();
        trip_diagnostic_[25] = !reason && handoff_.ready() ? 1. : 0.;
        const auto& counts = handoff_.counts();
        std::copy(counts.begin(), counts.end(), trip_diagnostic_.begin()+26);
        trip_diagnostic_[34] = handoff_.longest();
        trip_diagnostic_[35] = handoff_.lastMask();
      }
    }
  };
  const auto latch = [&](int reason, int detail) {
    if (trip_) return;
    trip_ = reason;
    trip_position_ = position;
    trip_orientation_ = orientation;
    update_diagnostic(reason,detail);
  };
  if (windowed_hold_check_ && !trip_) update_diagnostic(0,0);
  const auto record_update = [&]() {
    if (trace_.frozen()) return;
    TactileTraceRow row{};
    std::size_t column = 0;
    const auto scalar = [&](double value) { row[column++] = value; };
    const auto append = [&](const auto& values) {
      for (std::size_t i = 0; i < static_cast<std::size_t>(values.size()); ++i)
        row[column++] = values[i];
    };
    scalar(static_cast<double>(update_count_)); scalar(dt); scalar(now-started_);
    scalar(static_cast<double>(trip_)); scalar(trip_diagnostic_[2]);
    scalar(static_cast<double>(finite_mask));
    append(q); append(dq); append(position); append(desired_);
    append(velocity); append(wrench); append(state.tau_J); append(last_torque);
    append(calculated_torque); append(sent_torque); append(coriolis);
    scalar(target.valid ? 1. : 0.); scalar(target.received > 0. ? now-target.received : missing);
    scalar(joint_speed); scalar(static_cast<double>(fastest_joint+1));
    scalar(tcp_speed); scalar(velocity.tail<3>().norm());
    scalar((position-anchor_).norm());
    scalar(orientation.coeffs().allFinite() ? orientation_.angularDistance(orientation) : missing);
    scalar(calculated ? 1. : 0.);
    scalar(target.valid ? (target.position-anchor_).norm() : missing);
    trace_.push(row);
    if (trip_) trace_.freeze();
  };
  if (numeric_fault) {
    latch(6, numeric_fault);
    for (int i = 0; i < 7; ++i) {
      sent_torque[i] = std::isfinite(last_torque[i]) ? last_torque[i] : 0.0;
      joints_[i].setCommand(sent_torque[i]);
    }
    record_update();
    publishStatus();
    return;
  }
  if (bootstrap && dt == 0.0) {
    if (windowed_hold_check_ && speed_fault) latch(4,0);
    for (int i = 0; i < 7; ++i) joints_[i].setCommand(last_torque[i]);
    record_update();
    publishStatus();
    return;
  }
  int reason = 0;
  if ((now-started_ > kHeartbeat && (!target.valid || now-target.received > kHeartbeat)) ||
           (target.received > started_ && !target.valid)) reason = 1;
  else if (wrench.head<3>().norm() > 8.0 || (wrench-wrench_anchor_).head<3>().norm() > 3.0 ||
           wrench.tail<3>().norm() > 3.0) reason = 2;
  else if ((position-anchor_).norm() > (windowed_hold_check_ ? .00015 : kActualTravel) ||
           (q-q_anchor_).cwiseAbs().maxCoeff() > 0.03)
    reason = 3;
  else if (speed_fault)
    reason = 4;
  else if (orientation_.angularDistance(orientation) > 0.035) reason = 5;
  else if (target.valid && ((target.position-anchor_).norm() > kTravel+1e-8 ||
                            orientation_.angularDistance(target.orientation) > 0.001)) reason = 7;
  else if (windowed_hold_check_ && target.valid && (target.position-anchor_).norm() > .00015)
    reason = 7;
  else if (now-started_ > (hold_profile_ == HoldProfile::StationaryMargin ? 4.0 : 60.0)) reason = 8;
  if (reason) latch(reason, 0);
  if (trip_) {
    desired_ = trip_position_;
  } else if (windowed_hold_check_) {
    // Qualification mode cannot translate even if a client sends a path.
    desired_ = anchor_;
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
  Eigen::Matrix<double, 6, 1> task;
  task.head<3>() = -kStiffness*error.head<3>() - 2*std::sqrt(kStiffness)*velocity.head<3>();
  task.tail<3>() = -kRotationStiffness*error.tail<3>() -
      2*std::sqrt(kRotationStiffness)*velocity.tail<3>();
  // Frozen at init from the first unloaded stationary window; NEVER refreshed
  // on starting(), including the loaded hold/retreat controller restarts.
  task = capTactileTask(task+hold_wrench_, hold_profile_);
  Eigen::MatrixXd inverse;
  pseudoInverse(jacobian.transpose(), inverse);
  const Eigen::Matrix<double, 7, 1> null_torque =
      (Eigen::Matrix<double, 7, 7>::Identity()-jacobian.transpose()*inverse)*
      ((q_anchor_-q)-2.0*dq);
  const Eigen::Matrix<double, 7, 1> desired_torque = jacobian.transpose()*task+null_torque+coriolis;
  calculated_torque = desired_torque;
  calculated = true;
  if (!desired_torque.allFinite()) {
    latch(6, 10);
    for (int i = 0; i < 7; ++i) {
      sent_torque[i] = std::isfinite(last_torque[i]) ? last_torque[i] : 0.0;
      joints_[i].setCommand(sent_torque[i]);
    }
    record_update();
    publishStatus();
    return;
  }
  const double rate_step = 100.0*std::max(0.0, std::min(dt, 0.002));
  for (int i = 0; i < 7; ++i) {
    const double delta = desired_torque[i]-last_torque[i];
    sent_torque[i] = last_torque[i]+std::max(-rate_step, std::min(rate_step, delta));
    joints_[i].setCommand(sent_torque[i]);
  }
  if (handoff_check_ && !trip_) {
    // ROS runs update() once more on readOnce() after MotionFinished,
    // before stopping(). Keep all safety checks above, but never replace the
    // final controlled sample or count this idle update toward a quiet exit.
    if (state.robot_mode != franka::RobotMode::kMove) return;
    handoff_.update(dt, (position-anchor_).norm(), joint_speed, tcp_speed,
                    speed_reading.ready, speed_reading.window_speed, last_torque, sent_torque);
    update_diagnostic(0, 0);
    last_active_diagnostic_ = trip_diagnostic_;
    have_active_frame_ = true;
  }
  record_update();
  if (++counter_ % 10 == 0 || trip_) publishStatus();
}
// Load only to review a saved torque reference. No command interface, no
// activation, no target subscriber and no changes to the robot model.
class TactileHoldReview : public controller_interface::MultiInterfaceController<
    franka_hw::FrankaModelInterface, franka_hw::FrankaStateInterface> {
 public:
  bool init(hardware_interface::RobotHW* hw, ros::NodeHandle& nh) override {
    auto* models = hw->get<franka_hw::FrankaModelInterface>();
    auto* states = hw->get<franka_hw::FrankaStateInterface>();
    std::string arm;
    std::vector<double> q, tau, com, tool;
    double mass;
    if (!models || !states || !nh.getParam("arm_id", arm) ||
        !nh.getParam("q_rad", q) || q.size()!=7 ||
        !nh.getParam("measured_torque_nm", tau) || tau.size()!=7 ||
        !nh.getParam("m_total_kg", mass) || !std::isfinite(mass) ||
        !nh.getParam("F_x_Ctotal_m", com) || com.size()!=3 ||
        !nh.getParam("tool_col_major", tool) || tool.size()!=16) return false;
    const auto state = states->getHandle(arm+"_robot").getRobotState();
    const auto model = models->getHandle(arm+"_model");
    if (std::abs(state.m_total-mass)>1e-6) return false;
    for (std::size_t i=0; i<3; ++i) {
      if (!std::isfinite(com[i]) || std::abs(com[i]-state.F_x_Ctotal[i])>1e-6) return false;
    }
    for (std::size_t i=0; i<16; ++i) {
      if (!std::isfinite(tool[i]) || std::abs(tool[i]-state.F_T_EE[i])>1e-6) return false;
    }
    std::array<double, 7> angles;
    for (std::size_t i=0; i<7; ++i) {
      if (!std::isfinite(q[i]) || !std::isfinite(tau[i])) return false;
      angles[i] = q[i];
    }
    const auto g = model.getGravity(angles, mass, state.F_x_Ctotal);
    const auto j = model.getZeroJacobian(franka::Frame::kEndEffector, angles,
                                        state.F_T_EE, state.EE_T_K);
    TactileWrench unused;
    HoldCheckDetails details;
    bool margin = false;
    nh.param("stationary_margin", margin, false);
    const auto profile = margin ? HoldProfile::StationaryMargin : HoldProfile::Standard;
    const int code = tactileStaticHold(Eigen::Map<const TactileJacobian>(j.data()),
        Eigen::Map<const TactileJointTorque>(tau.data()),
        Eigen::Map<const TactileJointTorque>(g.data()), unused, &details, profile);
    publishHoldCheck(nh, code, details, g, tau, profile);
    if (details.finite) {
      nh.setParam("hold_review/jacobian_col_major", std::vector<double>(j.begin(), j.end()));
    }
    return true;
  }
  void update(const ros::Time&, const ros::Duration&) override {}
};
}  // namespace franka_example_controllers

PLUGINLIB_EXPORT_CLASS(franka_example_controllers::TactilePressController,
                       controller_interface::ControllerBase)
PLUGINLIB_EXPORT_CLASS(franka_example_controllers::TactileHoldReview,
                       controller_interface::ControllerBase)
