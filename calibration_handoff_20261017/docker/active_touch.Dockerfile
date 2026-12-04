FROM calibration-handoff:noetic
COPY src/franka_ros/franka_control/src/franka_control_node.cpp /workspace/calibration_handoff/src/franka_ros/franka_control/src/franka_control_node.cpp
COPY src/franka_ros/franka_example_controllers/ /workspace/calibration_handoff/src/franka_ros/franka_example_controllers/
RUN source /opt/ros/noetic/setup.bash && \
    source /workspace/calibration_handoff/devel/setup.bash && \
    catkin build --workspace /workspace/calibration_handoff --no-status --no-deps \
      --jobs 2 franka_control franka_example_controllers && \
    touch /workspace/calibration_handoff/.control_exception_fix_v1 && \
    touch /workspace/calibration_handoff/.tactile_press_controller_v1 && \
    touch /workspace/calibration_handoff/.tactile_press_startup_fix_v2
