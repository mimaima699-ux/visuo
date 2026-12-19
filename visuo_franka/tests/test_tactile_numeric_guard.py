"""Compile and exercise the C++ guard used by the real-time controller."""
from pathlib import Path
import subprocess


def test_compiled_numeric_guard_preserves_period_bounds_and_identifies_each_bad_input(tmp_path):
    root = Path(__file__).resolve().parents[2]
    includes = root/'calibration_handoff_20261017/src/franka_ros/franka_example_controllers/include'
    source = tmp_path/'guard.cpp'
    source.write_text(r'''
#include <cassert>
#include <limits>
#include <franka_example_controllers/tactile_numeric_guard.h>
using franka_example_controllers::tactileNumericFault;
int main() {
  assert(tactileNumericFault(0.,true,255)==0);
  assert(tactileNumericFault(0.,false,255)==1);
  assert(tactileNumericFault(-.001,true,255)==1);
  assert(tactileNumericFault(.010001,true,255)==1);
  assert(tactileNumericFault(.01,false,255)==0);
  assert(tactileNumericFault(.001,false,255)==0);
  assert(tactileNumericFault(std::numeric_limits<double>::quiet_NaN(),true,255)==1);
  assert(tactileNumericFault(std::numeric_limits<double>::infinity(),false,255)==1);
  for(unsigned int bit=0;bit<8;++bit) {
    assert(tactileNumericFault(.001,false,255 & ~(1u<<bit))==static_cast<int>(bit)+2);
    assert(tactileNumericFault(0.,true,255 & ~(1u<<bit))==static_cast<int>(bit)+2);
  }
}
''')
    binary = tmp_path/'guard'
    subprocess.run(['g++','-std=c++14','-Wall','-Wextra','-Werror','-I',str(includes),
                    str(source),'-o',str(binary)],check=True,capture_output=True,text=True)
    subprocess.run([str(binary)],check=True,timeout=5)
