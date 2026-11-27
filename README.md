# Wheeltec Gazebo simulation and ER2 pickup

This branch runs the Wheeltec robot in Gazebo Harmonic with ROS 2 Jazzy and MoveIt. Both terminals use the picker package at the root of this checkout. The tabletop scene includes a paper bag, bottle, can and small noodle cup. MoveIt loads the robot and its named poses. Gazebo supplies the scene, camera streams, controllers and object contacts.

## Start the simulation

Run in a Linux desktop terminal with Docker and X11 access:

```bash
git clone --branch gazebo-er2 --single-branch https://github.com/s-w3i/wheeltec-er2-pick.git
cd wheeltec-er2-pick
./simulation/run.sh
```

Use `./simulation/run.sh --headless` for a server without Gazebo GUI or RViz. The first launch builds the container image. Wait for the trajectory controllers to start.

## Run ER2 in a second terminal

From the checkout root:

```bash
python3 simulation/er2_pick.py "paper bag"
```

The wrapper launches `er2_pick.launch.py use_sim_time:=true` in the running simulation container. It reads `GEMINI_API_KEY` from your shell or asks for it at a hidden prompt. Change the target text to pick another item. Simulation uses the ER2 vision path by default. The hardware SAM 3 runtime is external to the Docker image.

To check cameras, TF and MoveIt without motion or an API key:

```bash
docker exec wheeltec-tabletop bash -c 'source /tmp/er2_ws/install/setup.bash && ros2 launch wheeltec_er2_pick er2_pick.launch.py use_sim_time:=true check_only:=true'
```

Stop the twin with Ctrl+C in the first terminal or `docker stop -t 15 wheeltec-tabletop`. The simulator uses ROS domain 73 inside its own container. Model sources and adaptations are documented in [simulation/ASSETS.md](simulation/ASSETS.md).

## Hardware handover

This handover starts with the physical robot already running. Use a Jetson terminal with the same ROS 2 Jazzy environment, DDS settings and ROS domain as the cameras and MoveIt. Domain 122 was used on the recorded setup.

Give the node a visible target such as `brown paper bag`. Gemini Robotics ER 2 locates it in the head camera, selects an approach, and refines the grasp using the wrist camera. MoveIt opens the gripper, approaches, closes and lifts 75 mm. After the arm reaches the lift pose, MoveIt sends the robot to `full_robot/table_height_all_zero` with the gripper closed. The task ends there. Placement and release are separate operations.

## Install once on the Jetson

Run in the robot's sourced ROS shell. Use a clean overlay workspace for this package.

```bash
mkdir -p ~/er2_ws/src
cd ~/er2_ws/src
git clone --branch hardware --single-branch https://github.com/s-w3i/wheeltec-er2-pick.git wheeltec_er2_pick
cd ~/er2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select wheeltec_er2_pick
source ~/er2_ws/install/setup.bash
```

For subsequent terminals, source the robot environment first, then `source ~/er2_ws/install/setup.bash`.

## Check connectivity before moving

```bash
ros2 launch wheeltec_er2_pick er2_pick.launch.py check_only:=true
```

This runs without an API key or motion. Look for `Camera, TF, MoveIt and named pose checks passed.` Open `head_camera.png` and `gripper_camera.png` in the printed `Camera record` directory. Confirm they show the current scene and that the head view includes the intended object. A pass verifies connectivity, transforms, usable depth and joint feedback. Grasp reachability is evaluated during pickup.

## Run an automatic pick

Set the key in the same terminal that will launch the node. The Jetson needs outbound HTTPS to the Gemini API. Head and wrist images are sent to Google.

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY && echo
export GEMINI_API_KEY
ros2 launch wheeltec_er2_pick er2_pick.launch.py 'target:=brown paper bag'
```

Change only the target description to select another item. **This command starts physical motion and closes the gripper automatically.** Hardware time and automatic operation are the defaults. The node requests velocity and acceleration scaling of 1.0 relative to the configured MoveIt joint limits. Keep the base stationary and the arm's transit path clear. MoveIt uses the robot's current planning scene.

## Read the outcome

| What you see | What to do |
|---|---|
| `Reached full_robot/table_height_all_zero` | The carry goal passed joint feedback checks. Confirm the item is still held at the final pose. |
| ER2 rejects the grasp or MoveIt reports an incomplete trajectory | Read the last rejection and inspect the wrist image and decision in the run directory. Check the selected surface, depth and reach before retrying. |
| `Awaiting .../confirm_grasp` | This prompt belongs to supervised mode. For automatic operation use the launch above with the current overlay sourced. |

Each run prints its directory under `/tmp/er2-pick-*`. For a hardware issue, save the target text, terminal error, wrist proposal and `before_close.png` when available. Keep camera records local unless the team intends to share them.

## If the connectivity check fails

- **Camera timeout or missing depth.** Check `/head_camera/color/image_raw` and `/gripper_camera/color/image_raw` for fresh messages, then check `depth/image_raw` and `color/camera_info` in each camera namespace. Cropped wrist depth also uses `/gripper_camera/depth/camera_info`. On the recorded wrist the color image was 640×480 and registered depth was 640×400. The uncovered rows have unknown depth.
- **TF error.** Check the optical frame at the camera timestamp. For the wrist, start with `ros2 run tf2_ros tf2_echo base_footprint gripper_camera_color_optical_frame`.
- **MoveIt unavailable.** Check the shell's ROS domain and DDS configuration, then use `ros2 action list` for `/move_action` and `/execute_trajectory`. Use `ros2 service list` for `/compute_ik`, `/compute_cartesian_path`, `/get_planning_scene` and `/move_group/get_parameters`. The node reads the active SRDF, including gripper `open` and `close`. It can compose the carry goal from `zaxis/table_height` and `arm/all_zero` on older SRDFs.
- **Gemini authentication or network error.** Check that `GEMINI_API_KEY` is exported in the launch terminal and that the Jetson can reach `generativelanguage.googleapis.com`. Keep the key out of logs and issue reports.

## Optional supervised run

Add `supervised:=true` to the pickup launch if you want to inspect the wrist view before closing. From a second sourced terminal, call the service when the prompt appears.

```bash
ros2 service call /wheeltec_er2_pick/confirm_grasp std_srvs/srv/SetBool '{data: true}'
```

Send `{data: false}` at the prompt to end the sequence at its current pose.

## Handover status

The automatic close, two-camera retention check and carry sequence completed in the digital twin using a previously recorded grasp proposal and a live ER2 retention decision. The simulated paper bag rose 75.8 mm and shifted 2.8 mm relative to the gripper during carry. The receiving team's first physical pickup is still pending.
