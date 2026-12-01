#!/usr/bin/env bash
# 로봇에서 실행: V1-6S 계열 후보 3개 (2026-12-01)를 설치하고 킥 선택을 바꾼다.
#   kick_s4_35100 = S4 (킥 순간 발 높이 보너스) 35100, 기본 선택
#   kick_s3_34700 = S3 (휘두름 발 높이 보너스) 34700, 실물 비슷한 조건에 가장 강함, 공 느림
#   kick_s2_34900 = S2 (차는 발 높이·끌림 벌점) 34900, 발 가장 높이 듦, 헛차기 17 %
# 기존 kick_qc_mu10_34300 과 kick_power_22300는 그대로 두고, 그 이름으로도 고를 수 있다 (kick_qc_mu10_34300 으로 되돌리기).
# 모델만 바꾸기: bash install_s_kicks.sh kick_s3_34700   (start.sh 를 끈 상태에서)
source /opt/ros/humble/setup.bash
source /home/robo04/sim2real_ws/install/setup.bash
set -eu
SEL=${1:-kick_s4_35100}
IN=/home/robo04/incoming/robot_kick_models_20261201_s
WS=/home/robo04/sim2real_ws
LAUNCH=$WS/src/hsl_src/hsl_bringup/launch/real_role_trial.launch.py
MODELS=$WS/src/hsl_src/hsl_bringup/models
QC="kick_s4_35100 kick_s3_34700 kick_s2_34900"
if pgrep -af '[a]ctor_onnx_walkkick_v1'; then echo "킥 러너가 실행 중입니다. start.sh 를 종료하고 다시 실행하세요."; exit 1; fi
test -f "$MODELS/$SEL.onnx" || test -f "$IN/$SEL.onnx" || { echo "모르는 정책 이름: $SEL"; exit 1; }
cd "$IN"; sha256sum -c SHA256SUMS
BK=$(mktemp -d /home/robo04/incoming/kick_s_backup_XXXXXX); echo "BACKUP=$BK"
cp -- "$LAUNCH" "$BK/real_role_trial.launch.py"
for f in $QC; do
  [ -e "$MODELS/$f.onnx" ] && cp -- "$MODELS/$f.onnx" "$BK/"
  cp -- "$IN/$f.onnx" "$MODELS/$f.onnx"
done
python3 - "$LAUNCH" "$SEL.onnx" <<'PY'
import re, sys
from pathlib import Path
p, new = Path(sys.argv[1]), sys.argv[2]
t = p.read_text(encoding='utf-8')
pat = re.compile(r"(kicking = os\.path\.join\(hsl, 'models', ')([^']+\.onnx)('\))")
if len(pat.findall(t)) != 1:
    raise SystemExit('kicking 선택 줄이 정확히 1개가 아닙니다. 변경하지 않았습니다.')
old = pat.search(t).group(2)
p.write_text(pat.sub(lambda m: m.group(1) + new + m.group(3), t), encoding='utf-8')
print('KICK MODEL:', old, '->', new)
PY
cd "$WS"; set +u
colcon build --base-paths src --symlink-install --packages-select hsl_bringup
source install/setup.bash; set -u
SH=$(ros2 pkg prefix --share hsl_bringup)
grep -n 'kicking =' "$SH/launch/real_role_trial.launch.py"
sha256sum "$SH/models/kick_"*.onnx
