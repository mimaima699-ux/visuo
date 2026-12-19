FROM calibration-handoff:noetic
COPY src/franka_ros/franka_control/src/franka_control_node.cpp /workspace/calibration_handoff/src/franka_ros/franka_control/src/franka_control_node.cpp
COPY src/franka_ros/franka_example_controllers/ /workspace/calibration_handoff/src/franka_ros/franka_example_controllers/
COPY src/franka_ros/franka_gripper/src/franka_gripper_node.cpp /workspace/calibration_handoff/src/franka_ros/franka_gripper/src/franka_gripper_node.cpp
RUN source /opt/ros/noetic/setup.bash && \
    source /workspace/calibration_handoff/devel/setup.bash && \
    catkin build --workspace /workspace/calibration_handoff --no-status --no-deps \
      --jobs 2 franka_control franka_example_controllers franka_gripper && \
    touch /workspace/calibration_handoff/.control_exception_fix_v1 && \
    touch /workspace/calibration_handoff/.tactile_press_controller_v1 && \
    touch /workspace/calibration_handoff/.tactile_press_startup_fix_v2 && \
    touch /workspace/calibration_handoff/.tactile_press_trip_diagnostics_v3 && \
    touch /workspace/calibration_handoff/.tactile_press_rt_trace_v4 && \
    touch /workspace/calibration_handoff/.tactile_press_static_hold_v5 && \
    touch /workspace/calibration_handoff/.tactile_press_windowed_hold_v6 && \
    touch /workspace/calibration_handoff/.tactile_hold_review_v7 && \
    touch /workspace/calibration_handoff/.tactile_stationary_margin_v8 && \
    touch /workspace/calibration_handoff/.tactile_handoff_v10 && \
    touch /workspace/calibration_handoff/.gripper_feedback_fresh_v1
