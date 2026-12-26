#!/bin/bash
# One Gazebo flight: PX4 + Gazebo (headless), the DDS agent, PX4's takeoff, then wingjepa_node.py (lockstep; commands
# from planner.py, or from PX4's own controller with --controller px4). Start planner.py separately.
#   AIRCRAFT=nominal|heavy bash sitl/fly_gz.sh <output directory> [node options]
# nominal: Gazebo model advanced_plane (unchanged). heavy: model advanced_plane_heavy (mass +30 %, inertias +40 %,
# sitl/models/advanced_plane_heavy), same airframe (4008) and same PX4 parameters.
# Optional: PX4 (PX4-Autopilot directory), PX4_WS (ROS 2 workspace with px4_msgs), AGENT (MicroXRCEAgent binary).
# PX4 is started the way `make px4_sitl gz_advanced_plane` starts it (binary run from the build directory), but without
# make, so the Gazebo model can be changed without a new airframe or a rebuild. It runs in its own working directory
# (rootfs_wingjepa, parameters copied once from rootfs), so the parameter changes below stay out of your PX4 setup.
# WARNING: stops every PX4, Gazebo and MicroXRCEAgent already running on the machine.
OUT=$(realpath -m "${1:?output directory}")
shift
AIRCRAFT=${AIRCRAFT:-nominal}
case $AIRCRAFT in
  nominal) MODEL=advanced_plane ;;
  heavy) MODEL=advanced_plane_heavy ;;
  *) echo "unknown AIRCRAFT $AIRCRAFT"; exit 1 ;;
esac
PX4=${PX4:-$HOME/PX4-Autopilot}
PX4_WS=${PX4_WS:-$HOME/px4_ws}
AGENT=${AGENT:-MicroXRCEAgent}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
[ -f "$PX4/Tools/simulation/gz/models/$MODEL/model.sdf" ] || { echo "no Gazebo model $MODEL in $PX4"; exit 1; }
[ -x "$PX4/build/px4_sitl_default/bin/px4" ] || { echo "PX4 SITL is not built in $PX4"; exit 1; }
command -v "$AGENT" > /dev/null || { echo "no $AGENT: set AGENT to its path"; exit 1; }

cleanup(){
  pkill -f wingjepa_node; pkill -f MicroXRCEAgent; pkill -x px4; pkill -f "gz sim"
  # wait until they are really gone (a PX4 still alive makes the next one exit: "server already running")
  for i in $(seq 20); do pgrep -x px4 > /dev/null || pgrep -f "gz sim" > /dev/null || break; sleep 0.5; done
  pkill -9 -x px4; pkill -9 -f "gz sim"; pkill -9 -f MicroXRCEAgent
  sleep 1
}
# only one flight at a time: stop any other copy of this script first
for p in $(pgrep -f "fly_gz"); do [ "$p" != "$$" ] && [ "$p" != "$PPID" ] && kill "$p" 2>/dev/null; done
cleanup 2>/dev/null
trap cleanup EXIT

echo "aircraft $AIRCRAFT (model $MODEL), node options: $*" > "$OUT/fly.txt"
WORK=$PX4/build/px4_sitl_default/rootfs_wingjepa
if [ ! -d "$WORK" ]; then
  mkdir -p "$WORK/fs"
  cp -n "$PX4"/build/px4_sitl_default/rootfs/fs/{parameters.bson,dataman} "$WORK/fs/"
fi
"$AGENT" udp4 -p 8888 > "$OUT/agent.log" 2>&1 &
# UXRCE_DDS_SYNCT 0: no DDS time synchronisation, odometry stamped with PX4's lockstep clock (wingjepa_node.py, now_us)
(cd "$WORK" && tail -f /dev/null | HEADLESS=1 PX4_SYS_AUTOSTART=4008 PX4_PARAM_UXRCE_DDS_SYNCT=0 \
  PX4_SIM_MODEL=gz_$MODEL GZ_IP=127.0.0.1 ../bin/px4 > "$OUT/px4.log" 2>&1) &
for i in $(seq 180); do grep -q "Gazebo world is ready" "$OUT/px4.log" && break; sleep 1; done
grep -q "Gazebo world is ready" "$OUT/px4.log" || { echo "Gazebo not ready, see $OUT/px4.log"; exit 1; }
sleep 5
cd "$WORK"
P=../bin/px4-param
$P set NAV_DLL_ACT 0 > /dev/null          # no ground station
$P set MIS_TAKEOFF_ALT 130 > /dev/null
$P set FD_FAIL_R 0 > /dev/null            # no attitude-failure flag at large bank / pitch
$P set FD_FAIL_P 0 > /dev/null
$P set COM_OF_LOSS_T 5 > /dev/null        # offboard loss timeout (s): lockstep steps are short anyway
for i in $(seq 120); do grep -q "Ready for takeoff" "$OUT/px4.log" && break; sleep 1; done
grep -q "Ready for takeoff" "$OUT/px4.log" || { echo "PX4 not ready, see $OUT/px4.log"; exit 1; }
../bin/px4-commander takeoff
echo "PX4 is taking off"
source /opt/ros/jazzy/setup.bash
source "$PX4_WS/install/setup.bash"
cd "$HERE"
timeout 3600 python3 wingjepa_node.py "$OUT/flight.csv" --model-name "${MODEL}_0" "$@" 2>&1 | tee "$OUT/node.log"
sleep 2
echo "flight written to $OUT"
