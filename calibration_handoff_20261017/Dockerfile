FROM ubuntu:20.04

ARG DEBIAN_FRONTEND=noninteractive
ARG ROS_DISTRO=noetic
ARG LIBFRANKA_VERSION=0.9.2
ARG K4A_VERSION=1.4.2
ARG PYK4A_VERSION=1.5.0
ENV TZ=Etc/UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 ROS_DISTRO=noetic \
    WORKSPACE_ROOT=/workspace/calibration_handoff PYTHONUNBUFFERED=1 \
    DISABLE_ROS1_EOL_WARNINGS=1
SHELL ["/bin/bash", "-lc"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl gnupg2 lsb-release software-properties-common tzdata && \
    curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | apt-key add - && \
    echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros1.list && \
    rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git libboost-all-dev libeigen3-dev libpoco-dev \
      libopencv-dev liborocos-kdl-dev libyaml-cpp-dev pkg-config wget \
      python3 python3-catkin-tools python3-dev python3-empy python3-numpy \
      python3-opencv python3-pip python3-rosdep python3-rospkg python3-scipy \
      python3-yaml cython3 libsoundio1 usbutils \
      ros-${ROS_DISTRO}-desktop-full ros-${ROS_DISTRO}-angles \
      ros-${ROS_DISTRO}-combined-robot-hw ros-${ROS_DISTRO}-control-msgs \
      ros-${ROS_DISTRO}-control-toolbox ros-${ROS_DISTRO}-controller-interface \
      ros-${ROS_DISTRO}-controller-manager ros-${ROS_DISTRO}-dynamic-reconfigure \
      ros-${ROS_DISTRO}-eigen-conversions ros-${ROS_DISTRO}-gazebo-dev \
      ros-${ROS_DISTRO}-gazebo-ros ros-${ROS_DISTRO}-gazebo-ros-control \
      ros-${ROS_DISTRO}-hardware-interface ros-${ROS_DISTRO}-interactive-markers \
      ros-${ROS_DISTRO}-joint-limits-interface ros-${ROS_DISTRO}-joint-state-publisher \
      ros-${ROS_DISTRO}-joint-trajectory-controller ros-${ROS_DISTRO}-kdl-parser \
      ros-${ROS_DISTRO}-pluginlib ros-${ROS_DISTRO}-realtime-tools \
      ros-${ROS_DISTRO}-robot-state-publisher ros-${ROS_DISTRO}-ros-control \
      ros-${ROS_DISTRO}-ros-controllers ros-${ROS_DISTRO}-tf \
      ros-${ROS_DISTRO}-tf-conversions ros-${ROS_DISTRO}-tf2-msgs \
      ros-${ROS_DISTRO}-transmission-interface ros-${ROS_DISTRO}-xacro && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --branch ${LIBFRANKA_VERSION} --depth 1 --recursive --shallow-submodules \
      https://github.com/frankaemika/libfranka.git /tmp/libfranka && \
    git -C /tmp/libfranka submodule update --init --recursive && \
    cmake -S /tmp/libfranka -B /tmp/libfranka/build \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF && \
    cmake --build /tmp/libfranka/build -j4 && cmake --install /tmp/libfranka/build && \
    rm -rf /tmp/libfranka && echo /usr/local/lib > /etc/ld.so.conf.d/usr-local.conf && ldconfig

RUN curl -fsSL "https://packages.microsoft.com/ubuntu/18.04/prod/pool/main/libk/libk4a1.4/libk4a1.4_${K4A_VERSION}_amd64.deb" -o /tmp/libk4a.deb && \
    curl -fsSL "https://packages.microsoft.com/ubuntu/18.04/prod/pool/main/libk/libk4a1.4-dev/libk4a1.4-dev_${K4A_VERSION}_amd64.deb" -o /tmp/libk4a-dev.deb && \
    curl -fsSL "https://packages.microsoft.com/ubuntu/18.04/prod/pool/main/k/k4a-tools/k4a-tools_${K4A_VERSION}_amd64.deb" -o /tmp/k4a-tools.deb && \
    echo "1f090b65f696f78739507d0f55f3280d5df6330401b825616ef9eca0125ba8b7  /tmp/libk4a.deb" | sha256sum -c - && \
    echo "f7e694eae34c4b8216f249f0bf23eb0f3fd9ea00538d41b214c9e8ac2da2b3bc  /tmp/libk4a-dev.deb" | sha256sum -c - && \
    echo "eb3a62cf307575e960cb68056a2d8818eee26fd6597265dcdcdfe930014a33c7  /tmp/k4a-tools.deb" | sha256sum -c - && \
    ACCEPT_EULA=Y apt-get install -y /tmp/libk4a.deb /tmp/libk4a-dev.deb /tmp/k4a-tools.deb && \
    rm -f /tmp/libk4a.deb /tmp/libk4a-dev.deb /tmp/k4a-tools.deb && \
    echo "pyk4a==${PYK4A_VERSION} --hash=sha256:57e1c69a39e936e1610771401ad68f0c9b3788d14c2f4998678854904d3c2d1b" > /tmp/requirements-kinect.txt && \
    pip3 install --no-cache-dir --require-hashes --no-build-isolation --no-use-pep517 -r /tmp/requirements-kinect.txt && \
    pip3 install --no-cache-dir matplotlib && \
    rm -f /tmp/requirements-kinect.txt && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/calibration_handoff
COPY src/ ./src/
COPY calibration/ ./calibration/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY launch/ ./launch/
COPY docker/ros_entrypoint.sh /ros_entrypoint.sh
RUN source /opt/ros/${ROS_DISTRO}/setup.bash && \
    catkin config --workspace /workspace/calibration_handoff --init --extend /opt/ros/${ROS_DISTRO} && \
    catkin build --workspace /workspace/calibration_handoff --no-status \
      --cmake-args -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 && \
    chmod +x /ros_entrypoint.sh && \
    python3 -c 'import cv2, numpy, pyk4a, rospy, scipy, matplotlib'
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
