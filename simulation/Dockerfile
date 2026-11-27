FROM ros:jazzy-ros-base
SHELL ["/bin/bash", "-c"]
RUN apt-get -o Acquire::Retries=3 update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ros-jazzy-moveit-ros-move-group ros-jazzy-moveit-kinematics ros-jazzy-moveit-planners-ompl ros-jazzy-moveit-simple-controller-manager ros-jazzy-moveit-ros-visualization ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge ros-jazzy-gz-ros2-control ros-jazzy-joint-state-broadcaster ros-jazzy-joint-trajectory-controller ros-jazzy-robot-state-publisher ros-jazzy-rviz2 mesa-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /sim
RUN apt-get -o Acquire::Retries=3 update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-opencv && rm -rf /var/lib/apt/lists/*
