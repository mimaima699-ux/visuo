"""Execute the actual C++ history buffer and unchanged speed protections."""
from pathlib import Path
import subprocess
import os

from active_touch_startup import TRACE_COLUMNS


def test_compiled_rt_trace_is_bounded_chronological_and_freezes_at_trigger(tmp_path):
    root = Path(__file__).resolve().parents[2]
    includes = root/'calibration_handoff_20261017/src/franka_ros/franka_example_controllers/include'
    source = tmp_path/'trace.cpp'
    source.write_text(r'''
#include <cassert>
#include <vector>
#include <franka_example_controllers/tactile_rt_trace.h>
using namespace franka_example_controllers;
int main() {
  assert(kTactileJointSpeedLimit == .08 && kTactileTcpSpeedLimit == .005);
  assert(tactileSpeedFault(.08, .005) == 0);
  assert(tactileSpeedFault(.080001, .005) == 1);
  assert(tactileSpeedFault(.08, .005001) == 2);
  assert(tactileSpeedFault(.080001, .005001) == 3);
  TactileRTTrace trace;
  TactileTraceRow row{};
  for (std::size_t n=0; n<kTactileTraceCapacity+3; ++n) {
    for (std::size_t c=0; c<row.size(); ++c) row[c] = n*1000.+c;
    trace.push(row);
  }
  trace.freeze(); row.fill(-1.); trace.push(row);
  assert(trace.frozen() && trace.size()==kTactileTraceCapacity);
  // Canary values prove copyChronological touches exactly the live rows.
  std::vector<double> out(kTactileTraceColumns*kTactileTraceCapacity+2, -5.);
  trace.copyChronological(out.begin()+1);
  assert(out.front()==-5. && out.back()==-5.);
  for (std::size_t n=0; n<kTactileTraceCapacity; ++n)
    for (std::size_t c=0; c<kTactileTraceColumns; ++c)
      assert(out[1+n*kTactileTraceColumns+c] == (n+3)*1000.+c);
  trace.reset(); row.fill(9.); trace.push(row);
  assert(!trace.frozen() && trace.size()==1);
  std::fill(out.begin(),out.end(),-5.); trace.copyChronological(out.begin()+1);
  assert(out[1]==9. && out[kTactileTraceColumns]==9.);
  assert(out[kTactileTraceColumns+1]==-5.);
}
''')
    binary = tmp_path/'trace'
    subprocess.run(['g++', '-std=c++14', '-Wall', '-Wextra', '-Werror',
                    '-fsanitize=address,undefined', '-I', str(includes), str(source),
                    '-o', str(binary)], check=True, capture_output=True, text=True)
    # LeakSanitizer cannot run under this environment's ptrace sandbox. Address
    # and undefined-behavior checks remain active for the ring/copy operations.
    subprocess.run([str(binary)], check=True, timeout=5, capture_output=True, text=True,
        env=dict(os.environ, ASAN_OPTIONS='detect_leaks=0'))
    # This field count is also verified against the decoder's public names.
    assert len(TRACE_COLUMNS) == 83
