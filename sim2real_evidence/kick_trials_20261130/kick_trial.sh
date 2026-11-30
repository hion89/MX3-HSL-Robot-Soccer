#!/usr/bin/env bash
# 로봇에서 실행: 킥 1회 시험. bag 기록 → 5 s 대기 → /kick_trigger 1회 → 12 s 기록 → 요약.
#   bash ~/kick_trials_20261130/kick_trial.sh <이름표>
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
set -u
TAG=${1:-trial}
D=~/kick_trials_20261130; mkdir -p $D; cd $D
LOG=/home/robo04/sim2real_ws/runtime_logs/$(ls -t /home/robo04/sim2real_ws/runtime_logs/ | grep real_roles_ | head -1)
grep -m1 "walkkick_v1_node.*ONNX loaded" $LOG | sed 's/.*ONNX loaded: /MODEL=/'
ST=$(timeout 5 ros2 topic echo --once /robot_state 2>/dev/null | head -1); echo "STATE=$ST"
case "$ST" in *NORMAL*) ;; *) echo "robot_state 가 NORMAL 이 아닙니다. 중단."; exit 1;; esac
N=${TAG}_$(date +%H%M%S)
setsid ros2 bag record -o $N /imu/data /imu/projected_gravity /robot_state /joint_goals /kick_done /joint_states /kick_trigger /motor_diagnostics /motor_fast > $N.rec.log 2>&1 &
BP=$!; sleep 5
python3 ~/kick_trials_20261126/kick_trigger_once.py 3
sleep 12; kill -INT -$BP 2>/dev/null || kill -INT $BP; sleep 3
echo BAG=$D/$N
python3 ~/kick_trials_20261126/kick_fast_series.py $N > ${N}_series.txt 2>&1
python3 ~/kick_trials_20261126/kick_bag_summary.py $N > ${N}_summary.txt 2>&1
grep -E "robot_state:|s roll|PWM>=95" ${N}_series.txt | head -20
