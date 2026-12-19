#pragma once
#include <cmath>

namespace franka_example_controllers {
// Bit order: q, dq, wrench, position, Jacobian, Coriolis, orientation, last torque.
// The one documented zero-duration bootstrap is the only period exception.
inline int tactileNumericFault(double dt, bool bootstrap, unsigned int finite_mask) {
  if (!std::isfinite(dt) || dt < 0.0 || dt > 0.01 || (dt == 0.0 && !bootstrap)) return 1;
  for (unsigned int bit = 0; bit < 8; ++bit) {
    if (!(finite_mask & (1u << bit))) return static_cast<int>(bit) + 2;
  }
  return 0;
}
}  // namespace franka_example_controllers
