#!/usr/bin/env bash
# 로봇에서 실행: 같은 모델로 킥 N 회 연속. 매 회 뒤 robot_state 가 NORMAL 로 8 s 연속 유지되면 다음 회.
#   bash ~/kick_trials_20261130/kick_series.sh <이름표> <횟수>
# NORMAL 이 아닌 다른 상태 (STOPPED 등) 로 120 s 안에 돌아오지 않으면 중단한다.
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
TAG=${1:?tag}; N=${2:-3}
state() { timeout 4 ros2 topic echo --once /robot_state 2>/dev/null | head -1 | sed 's/data: //'; }
wait_stable() {
  local ok=0 t0=$(date +%s)
  while :; do
    s=$(state)
    if [ "$s" = "NORMAL" ]; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge 4 ] && { echo "stable NORMAL"; return 0; }
    [ $(( $(date +%s) - t0 )) -gt 120 ] && { echo "120 s 안에 안정되지 않음 (마지막 상태 $s). 중단."; return 1; }
    sleep 2
  done
}
for i in $(seq 1 $N); do
  echo "=== $TAG run $i/$N"
  wait_stable || exit 1
  bash ~/kick_trials_20261130/kick_trial.sh ${TAG}_r$i || exit 1
done
wait_stable; echo SERIES_DONE
