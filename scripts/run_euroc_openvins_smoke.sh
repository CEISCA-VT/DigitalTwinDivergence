#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
flight="${1:-V2_01_easy}"
seconds="${2:-30}"
raw="$repo/public_datasets/euroc/$flight"
if [[ "$seconds" == full ]]; then
    output_name="${flight}.csv"
    log_name="${flight}_openvins_full.log"
    seconds=""
else
    output_name="${flight}_smoke_${seconds}s.csv"
    log_name="${flight}_openvins_${seconds}s.log"
fi
output="$repo/results/euroc_openvins_export/$output_name"
workspace="$HOME/openvins_ws"

test -f "$raw/mav0/imu0/data.csv"
test -f "$raw/mav0/cam0/data.csv"
test -f "$raw/mav0/cam1/data.csv"
test -f "$workspace/install/setup.bash"
if test -e "$output"; then
    echo "Refusing to overwrite $output" >&2
    exit 1
fi
mkdir -p "$(dirname "$output")"

sudo docker run --rm --network host \
    -e ROS_DOMAIN_ID=41 -e ROS_LOCALHOST_ONLY=1 \
    -e FLIGHT="$flight" -e REPLAY_SECONDS="$seconds" \
    -e OUTPUT_NAME="$output_name" -e LOG_NAME="$log_name" \
    -v "$repo:/repo" -v "$workspace:/ws" \
    openvins-humble bash -lc '
        set -eo pipefail
        source /opt/ros/humble/setup.bash
        source /ws/install/setup.bash
        set -u
        ros2 launch ov_msckf subscribe.launch.py config:=euroc_mav > "/repo/results/euroc_openvins_export/$LOG_NAME" 2>&1 &
        estimator_pid=$!
        trap "kill $estimator_pid 2>/dev/null || true" EXIT
        sleep 5
        capture_args=()
        if [[ -n "$REPLAY_SECONDS" ]]; then
            capture_args+=(--max-seconds "$REPLAY_SECONDS")
        fi
        python3 /repo/scripts/euroc_ros2_replay_capture.py \
          --flight "/repo/public_datasets/euroc/$FLIGHT" \
          --output "/repo/results/euroc_openvins_export/$OUTPUT_NAME" \
          "${capture_args[@]}"
    '
