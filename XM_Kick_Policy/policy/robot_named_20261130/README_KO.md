# 로봇에 설치한 V1-6QC 킥 정책 (2026-11-30)

V1-6QC 마찰 커리큘럼(발 마찰 0.45 → 1.1 단계 학습)을 통과한 체크포인트 6개다. robo04 `hsl_bringup/models` 에 같은 파일명으로 설치했고, `real_role_trial.launch.py` 의 `kicking` 줄은 `kick_qc_mu10_34300.onnx` 로 바꿨다. 기존 kick_* 4개는 그대로 있다.

- `kick_qc_mu045_32000.onnx`: 마찰 0.45 단계 32000.
- `kick_qc_mu0525_32200.onnx`: 마찰 0.525 단계 32200.
- `kick_qc_mu06_33000.onnx`: 마찰 0.6 단계 33000. MuJoCo 무작위 외력 평균 넘어짐이 28 %로 가장 낮다.
- `kick_qc_mu08_34200.onnx`: 마찰 0.8 단계 34200.
- `kick_qc_mu10_34300.onnx`: 마찰 1.0 단계 34300. MuJoCo 종합 1순위라 기본 선택이다. 공 속도 3.6~3.7 m/s다.
- `kick_qc_mu11_34700.onnx`: 마찰 1.1 단계 34700. Isaac 킥 성공률이 99 %다.

여섯 파일 모두 입력 265, 출력 12다. 해시는 `SHA256SUMS` 에 있다. 원본 체크포인트는 `isaac_ws/sim2real_evidence/kick_robust_20261116/ckpt_v16qc/` 에 있다.

모델 바꾸기: start.sh 를 끄고 로봇에서 `bash ~/incoming/robot_kick_models_20261130/install_qc_kicks.sh kick_qc_mu06_33000` 처럼 실행한다. 이름을 주지 않으면 kick_qc_mu10_34300 이다. 기존 이름(kick_push_31800 등)도 줄 수 있다. 스크립트 순서는 다음과 같다.
- 러너가 실행 중인지 확인한다.
- 해시를 검증한다.
- launch 파일과 기존 모델을 백업한다.
- `kicking` 줄을 바꾼다.
- hsl_bringup 을 빌드한다.
