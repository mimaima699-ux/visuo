#pragma once
#include <Eigen/Dense>
#include <Eigen/SVD>

namespace franka_example_controllers {
using TactileWrench = Eigen::Matrix<double, 6, 1>;
using TactileJointTorque = Eigen::Matrix<double, 7, 1>;
using TactileJacobian = Eigen::Matrix<double, 6, 7>;
struct HoldCheckDetails {
  double force_n{0.}, torque_nm{0.}, unexplained_nm{0.};
  bool finite{false};
};

// Opt-in stationary qualification only. Never infer limits from measured loads.
enum class HoldProfile { Standard, StationaryMargin };
struct HoldLimits { double joint_nm, reference_n, total_n; };
constexpr HoldLimits holdLimits(HoldProfile profile) {
  return profile == HoldProfile::StationaryMargin ? HoldLimits{1.10, 2.30, 2.50}
                                                  : HoldLimits{1., 2., 2.};
}

inline TactileWrench capTactileTask(TactileWrench task,
                                   HoldProfile profile = HoldProfile::Standard) {
  const double limit = holdLimits(profile).total_n;
  if (task.head<3>().norm() > limit) task.head<3>() *= limit/task.head<3>().norm();
  if (task.tail<3>().norm() > .5) task.tail<3>() *= .5/task.tail<3>().norm();
  return task;
}

// Called once, outside the RT update, using a stationary unloaded reference.
// Project only the observable static wrench. Do not inject null-space sensor
// residuals, re-estimate while touching, or add the robot's gravity twice.
inline int tactileStaticHold(const TactileJacobian& jacobian,
                             const TactileJointTorque& measured,
                             const TactileJointTorque& gravity, TactileWrench& wrench,
                             HoldCheckDetails* details = nullptr,
                             HoldProfile profile = HoldProfile::Standard) {
  wrench.setZero();
  if (details) *details = HoldCheckDetails{};
  if (!jacobian.allFinite() || !measured.allFinite() || !gravity.allFinite()) return 1;
  const TactileJointTorque residual = measured-gravity;
  const auto limits = holdLimits(profile);
  if (residual.cwiseAbs().maxCoeff() > limits.joint_nm || residual.norm() > 1.5) return 2;
  const Eigen::JacobiSVD<TactileJacobian> svd(jacobian, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if (svd.singularValues().minCoeff() < .05) return 3;
  const TactileWrench candidate = svd.matrixU() *
      svd.singularValues().cwiseInverse().asDiagonal() *
      svd.matrixV().leftCols<6>().transpose() * residual;
  if (!candidate.allFinite()) return 4;
  HoldCheckDetails check;
  check.force_n = candidate.head<3>().norm();
  check.torque_nm = candidate.tail<3>().norm();
  check.unexplained_nm = (residual-jacobian.transpose()*candidate).norm();
  check.finite = std::isfinite(check.force_n) && std::isfinite(check.torque_nm) &&
                 std::isfinite(check.unexplained_nm);
  if (details) *details = check;
  if (!check.finite || check.force_n > limits.reference_n || check.torque_nm > .5 ||
      check.unexplained_nm > .3) return 4;
  wrench = candidate;
  return 0;
}
}  // namespace franka_example_controllers
