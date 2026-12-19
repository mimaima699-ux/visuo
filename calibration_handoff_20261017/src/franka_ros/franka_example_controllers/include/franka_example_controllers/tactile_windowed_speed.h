#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace franka_example_controllers {

// Opt-in STATIONARY qualification only. The legacy instantaneous guard remains
// the default. These constants cannot be increased through ROS parameters.
constexpr double kHoldWindowSeconds = .010;
constexpr double kHoldWindowSpeed = .005;
constexpr double kHoldRawSpeedCeiling = .010;
struct HoldSpeedReading {
  unsigned int fault_mask{0};  // joint=1, raw TCP=2, window TCP=4
  double window_speed{0.}, window_span{0.}, peak_raw{0.}, peak_window{0.};
  std::size_t paused_updates{0};
  bool ready{false}, pause_target{true};
};

class TactileWindowedSpeed {
 public:
  void reset() { next_=count_=0; elapsed_=0.; reading_=HoldSpeedReading{}; }
  HoldSpeedReading update(double dt, const std::array<double,3>& position,
                          double joint_speed, double raw_tcp_speed) {
    // Invalid periods/states are rejected by the independent numeric guard
    // before this method is called. No allocation, ROS, or filtering of raw dq.
    elapsed_ += dt;
    rows_[next_] = Sample{elapsed_,position};
    next_=(next_+1)%rows_.size(); count_=std::min(count_+1,rows_.size());
    double best_span=0., speed=0.;
    for (std::size_t i=0;i<count_;++i) {
      const auto& row=rows_[i]; const double span=elapsed_-row.time;
      if (span+1e-12 < kHoldWindowSeconds || (best_span>0. && span>=best_span)) continue;
      double square=0.;
      for (std::size_t j=0;j<3;++j) square+=(position[j]-row.position[j])*(position[j]-row.position[j]);
      best_span=span; speed=std::sqrt(square)/span;
    }
    reading_.ready=best_span>0.;
    reading_.window_span=best_span; reading_.window_speed=speed;
    reading_.peak_raw=std::max(reading_.peak_raw,raw_tcp_speed);
    if (reading_.ready) reading_.peak_window=std::max(reading_.peak_window,speed);
    reading_.pause_target=!reading_.ready || raw_tcp_speed>kHoldWindowSpeed;
    if (reading_.pause_target) ++reading_.paused_updates;
    reading_.fault_mask=(joint_speed>.08 ? 1u:0u) |
        (raw_tcp_speed>=kHoldRawSpeedCeiling ? 2u:0u) |
        (reading_.ready && speed>kHoldWindowSpeed ? 4u:0u);
    return reading_;
  }
  const HoldSpeedReading& reading() const { return reading_; }
 private:
  struct Sample { double time{0.}; std::array<double,3> position{}; };
  std::array<Sample,32> rows_{};
  std::size_t next_{0},count_{0};
  double elapsed_{0.};
  HoldSpeedReading reading_{};
};
}  // namespace franka_example_controllers
