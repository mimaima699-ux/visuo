#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace franka_example_controllers {

constexpr double kTactileJointSpeedLimit = 0.08;  // rad/s, unchanged.
constexpr double kTactileTcpSpeedLimit = 0.005;   // m/s, unchanged.

inline unsigned int tactileSpeedFault(double joint_speed, double tcp_speed) {
  return (joint_speed > kTactileJointSpeedLimit ? 1u : 0u) |
         (tcp_speed > kTactileTcpSpeedLimit ? 2u : 0u);
}

// Wire order is shared with active_touch_startup.py. Every row is one actual
// update, including the triggering update. No resampling or ROS-rate inference.
constexpr std::size_t kTactileTraceColumns = 83;
constexpr std::size_t kTactileTraceCapacity = 128;
constexpr std::size_t kTactileTraceHeader = 34;
using TactileTraceRow = std::array<double, kTactileTraceColumns>;

class TactileRTTrace {
 public:
  void reset() { next_ = count_ = 0; frozen_ = false; }
  void push(const TactileTraceRow& row) {
    if (frozen_) return;
    rows_[next_] = row;
    next_ = (next_ + 1) % kTactileTraceCapacity;
    count_ = std::min(count_ + 1, kTactileTraceCapacity);
  }
  void freeze() { frozen_ = true; }
  bool frozen() const { return frozen_; }
  std::size_t size() const { return count_; }
  // Caller allocates the output once, outside the real-time loop.
  template <typename Iterator>
  void copyChronological(Iterator output) const {
    const auto first = count_ == kTactileTraceCapacity ? next_ : 0;
    for (std::size_t i = 0; i < count_; ++i) {
      const auto& row = rows_[(first + i) % kTactileTraceCapacity];
      output = std::copy(row.begin(), row.end(), output);
    }
  }

 private:
  std::array<TactileTraceRow, kTactileTraceCapacity> rows_{};
  std::size_t next_{0}, count_{0};
  bool frozen_{false};
};
}  // namespace franka_example_controllers
