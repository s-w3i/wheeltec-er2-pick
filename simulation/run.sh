#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
gui=true
small_cup=1
for option in "$@"; do
    case "$option" in
        --headless) gui=false ;;
        --small-cup) small_cup=1 ;;
        --full-size-cup) small_cup=0 ;;
        *) echo 'Usage: ./run.sh [--headless] [--small-cup | --full-size-cup]' >&2; exit 2 ;;
    esac
done
if ! docker image inspect wheeltec-er2-sim:jazzy >/dev/null 2>&1; then
    docker build -t wheeltec-er2-sim:jazzy - < Dockerfile
fi
args=(--rm --init --name wheeltec-tabletop --network bridge --shm-size=1g
      -v "$PWD:/sim:ro" -v "$(dirname "$PWD"):/src/wheeltec_er2_pick:ro" -e TABLETOP_SMALL_CUP="$small_cup" -e ROS_DOMAIN_ID=73 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
      -e GZ_PARTITION=wheeltec_tabletop_sim -e GZ_IP=127.0.0.1 -e QT_X11_NO_MITSHM=1)
# On this hybrid ThinkPad Mesa renders on Intel. Exposing the NVIDIA DRM card
# without its matching driver makes Ogre's offscreen EGL selection fail.
if [[ -d /dev/dri ]]; then
    intel=()
    for node in /sys/class/drm/{card[0-9]*,renderD*}; do
        if [[ -e "/dev/dri/${node##*/}" && -r "$node/device/vendor" && $(cat "$node/device/vendor") == 0x8086 ]]; then
            intel+=(--device "/dev/dri/${node##*/}")
        fi
    done
    if ((${#intel[@]})); then args+=("${intel[@]}"); else args+=(--device /dev/dri); fi
fi
if [[ "$gui" == true ]]; then
    : "${DISPLAY:?Start in a desktop terminal or use --headless}"
    auth=$(mktemp)
    trap 'rm -f "$auth"' EXIT
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth" nmerge -
    args+=(-e DISPLAY -e XAUTHORITY=/tmp/tabletop.xauth -v "$auth:/tmp/tabletop.xauth:ro" -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
fi
docker run "${args[@]}" wheeltec-er2-sim:jazzy bash -c '
    set -e
    source /opt/ros/jazzy/setup.bash
    mkdir -p /tmp/er2_ws
    cd /tmp/er2_ws
    colcon build --base-paths /src/wheeltec_er2_pick --packages-select wheeltec_er2_pick
    exec ros2 launch /sim/launch/tabletop.launch.py gui:="$1" rviz:="$1"
' _ "$gui"
