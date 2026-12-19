#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace franka_example_controllers {

// Stationary checks only. Inspect a bounded suffix of actual control samples,
// never an idle controller-manager callback or an unbounded range since start.
class TactileHandoff {
 public:
  enum Reason : std::size_t { Period, Position, Joint, Raw, Warmup, Window, Gap, Band, Reasons };
  void reset() {
    clear();
    raw_above_limit_ = last_mask_ = 0;
    longest_ = 0.;
    counts_.fill(0);
  }

  template <typename Previous, typename Sent>
  void update(double dt, double displacement, double joint_speed, double raw_speed,
              bool window_ready, double window_speed, const Previous& previous,
              const Sent& sent) {
    if (raw_speed > .005) ++raw_above_limit_;
    unsigned int mask = 0;
    if (!(dt > 0. && dt <= .002)) mask |= 1u << Period;
    if (!(displacement >= 0. && displacement <= .00008)) mask |= 1u << Position;
    if (!(joint_speed >= 0. && joint_speed <= .01)) mask |= 1u << Joint;
    if (!(raw_speed >= 0. && raw_speed <= .005)) mask |= 1u << Raw;
    if (!window_ready) mask |= 1u << Warmup;
    if (!(window_speed >= 0. && window_speed <= .0005)) mask |= 1u << Window;
    Sample& row = rows_[next_];
    row.dt = dt;
    for (std::size_t k = 0; k < 7; ++k) {
      if (!std::isfinite(previous[k]) || !std::isfinite(sent[k]) ||
          std::abs(previous[k]-sent[k]) > .05) mask |= 1u << Gap;
      row.low[k] = std::min(previous[k], sent[k]);
      row.high[k] = std::max(previous[k], sent[k]);
    }
    if (mask) {
      reject(mask);
      clear();
      return;
    }
    next_ = (next_+1) % rows_.size();
    count_ = std::min(count_+1, rows_.size());
    // A band violation discards only the incompatible prefix. Preserve all
    // good recent cycles, including the current one. No dynamic allocation.
    auto low = row.low, high = row.high;
    span_ = band_ = 0.;
    for (std::size_t n = 0; n < count_; ++n) {
      const auto& r = rows_[(next_+rows_.size()-1-n) % rows_.size()];
      double range = band_;
      for (std::size_t k = 0; k < 7; ++k) {
        low[k] = std::min(low[k], r.low[k]);
        high[k] = std::max(high[k], r.high[k]);
        range = std::max(range, high[k]-low[k]);
      }
      if (range > .08) {
        reject(1u << Band);
        count_ = n;
        break;
      }
      band_ = range;
      if (n) span_ += rows_[(next_+rows_.size()-n) % rows_.size()].dt;
      if (span_ >= .080 && n >= 40) {
        count_ = n+1;
        break;
      }
    }
    longest_ = std::max(longest_, span_);
  }

  bool ready() const { return span_ >= .080 && count_ >= 41; }
  double span() const { return span_; }
  double band() const { return band_; }
  double longest() const { return longest_; }
  unsigned int rawAboveLimit() const { return raw_above_limit_; }
  unsigned int lastMask() const { return last_mask_; }
  const std::array<unsigned int, Reasons>& counts() const { return counts_; }

 private:
  void clear() { span_ = band_ = 0.; count_ = next_ = 0; }
  void reject(unsigned int mask) {
    last_mask_ = mask;
    for (std::size_t i=0; i<Reasons; ++i)
      if (mask & (1u << i)) ++counts_[i];
  }
  struct Sample { double dt; std::array<double, 7> low, high; };
  std::array<Sample, 128> rows_{};
  std::array<unsigned int, Reasons> counts_{};
  double span_{0.}, band_{0.}, longest_{0.};
  std::size_t count_{0}, next_{0};
  unsigned int raw_above_limit_{0}, last_mask_{0};
};
}  // namespace franka_example_controllers
