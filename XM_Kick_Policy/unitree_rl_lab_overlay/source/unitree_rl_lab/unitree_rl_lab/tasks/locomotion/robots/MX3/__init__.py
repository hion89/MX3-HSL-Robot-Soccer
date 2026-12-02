# unitree_rl_lab/tasks/locomotion/robots/MX3/__init__.py
# 원본에서 이 패키지의 태스크 등록 블록만 그대로 발췌했다 (원본 1209~1261 행).
# V1-5 는 V1-5B 의 부모 설정 (킥 세기 없음) 이라 일부 스크립트 기본 태스크로 남겨 둔다.
import gymnasium as gym


# ── V1-5: 경기 넘겨받기 조건 (2026-10-31) ─────────────────────────────
# W90B70 + convexhull·팔 내림·Profile Velocity·넘겨받기 상태 시작·공 믿음 오차·구르는 공.
# experiment 자동 유도 → unitree_mx3_walkkick_v1_5. W90B70 model_18200 에서 resume.
gym.register(
    id="Unitree-MX3-WalkKick-V1-5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_5_env:RobotV15EnvCfg"
        ),
        "play_env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_5_env:RobotV15PlayEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_sym_cfg:WalkKickPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Unitree-MX3-WalkKick-V1-5-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_5_env:RobotV15PlayEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_sym_cfg:WalkKickPPORunnerCfg"
        ),
    },
)


# ── V1-5B: v1_5 + 킥 세기 (2026-11-01). experiment → unitree_mx3_walkkick_v1_5b ──
gym.register(
    id="Unitree-MX3-WalkKick-V1-5B",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_5_env:RobotV15BEnvCfg",
        "play_env_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_5_env:RobotV15BPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_sym_cfg:WalkKickPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-MX3-WalkKick-V1-5B-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_5_env:RobotV15BPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_sym_cfg:WalkKickPPORunnerCfg",
    },
)


# ── V1-6: 디딤발 강건화 (2026-11-16). v1_5b 22300 에서 resume. 설명: walk_kick_v1_6_env.py 머리말 ──
#   A = 구동기 (DC 곡선·전압·β 커리큘럼) / B = A + 관측 지연 / C = 전체 (+ 바닥·러너 계약·디딤발 yaw 벌점)
_V16 = "unitree_rl_lab.tasks.locomotion.robots.MX3.walk_kick_v1_6_env"
_V16_AGENT = "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_sym_cfg:WalkKickPPORunnerCfg"
for _sfx, _train in (("A", "RobotV16AEnvCfg"), ("B", "RobotV16BEnvCfg"), ("C", "RobotV16CEnvCfg")):
    gym.register(
        id=f"Unitree-MX3-WalkKick-V1-6{_sfx}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": f"{_V16}:{_train}",
            "play_env_cfg_entry_point": f"{_V16}:RobotV16PlayEnvCfg",
            "rsl_rl_cfg_entry_point": _V16_AGENT,
        },
    )
for _sfx, _play in (("", "RobotV16PlayEnvCfg"), ("-Turf", "RobotV16PlayTurfEnvCfg"),
                    ("-IMU20", "RobotV16PlayIMU20EnvCfg"), ("-Volt106", "RobotV16PlayVolt106EnvCfg"),
                    ("-RealLike", "RobotV16PlayRealLikeEnvCfg"),
                    ("-Diag-ActFlat", "RobotV16DiagActFlatEnvCfg"), ("-Diag-Act", "RobotV16DiagActEnvCfg"),
                    ("-Diag-Obs", "RobotV16DiagObsEnvCfg"), ("-Diag-Surf", "RobotV16DiagSurfEnvCfg"),
                    ("-Diag-Ctr", "RobotV16DiagCtrEnvCfg")):
    gym.register(
        id=f"Unitree-MX3-WalkKick-V1-6-Play{_sfx}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": f"{_V16}:{_play}", "rsl_rl_cfg_entry_point": _V16_AGENT},
    )

# V1-6D (2026-11-19): C 에서 Explicit DC 모터를 뺀 학습 태스크 (22300 과 같은 ImplicitActuator)
gym.register(
    id="Unitree-MX3-WalkKick-V1-6D",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{_V16}:RobotV16DEnvCfg",
        "play_env_cfg_entry_point": f"{_V16}:RobotV16DPlayEnvCfg",
        "rsl_rl_cfg_entry_point": _V16_AGENT,
    },
)
for _sfx, _play in (("", "RobotV16DPlayEnvCfg"), ("-RealLike", "RobotV16DPlayRealLikeEnvCfg"),
                    ("-RealLike-Mass65", "RobotV16DPlayRealLikeMass65EnvCfg")):
    gym.register(
        id=f"Unitree-MX3-WalkKick-V1-6D-Play{_sfx}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": f"{_V16}:{_play}", "rsl_rl_cfg_entry_point": _V16_AGENT},
    )

# V1-6E (2026-11-19): D + 안 차기 벌점 (−8, 헛발질·다툼 제외) + 디딤발 yaw −0.02. 재생·평가는 V1-6D-Play / -RealLike 그대로 쓴다.
gym.register(
    id="Unitree-MX3-WalkKick-V1-6E",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{_V16}:RobotV16EEnvCfg",
        "play_env_cfg_entry_point": f"{_V16}:RobotV16EPlayEnvCfg",
        "rsl_rl_cfg_entry_point": _V16_AGENT,
    },
)

# V1-6F (2026-11-19): 보상은 V1-5B 와 같고 환경만 (관측 지연 + 바닥 + hold·필터). 재생·평가는 V1-6D-Play / -RealLike.
gym.register(
    id="Unitree-MX3-WalkKick-V1-6F",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{_V16}:RobotV16FEnvCfg",
        "play_env_cfg_entry_point": f"{_V16}:RobotV16DPlayEnvCfg",
        "rsl_rl_cfg_entry_point": _V16_AGENT,
    },
)

# V1-6G (2026-11-19): F + 안 차고 끝남 (데드라인·넘어짐 무관) −4. F model_23500 에서 이어 학습. 재생·평가는 V1-6D-Play / -RealLike.
gym.register(
    id="Unitree-MX3-WalkKick-V1-6G",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{_V16}:RobotV16GEnvCfg",
        "play_env_cfg_entry_point": f"{_V16}:RobotV16DPlayEnvCfg",
        "rsl_rl_cfg_entry_point": _V16_AGENT,
    },
)

# V1-6H (2026-11-20): F + 차기 전 플러스 보상 게이트 (H: α1·데드라인, H2: α1·1.5 s, H3: α0.5·1.5 s). 재생·평가는 V1-6D-Play / -RealLike.
# 2026-11-23: H 장기 학습 중 value loss 발산 롤백이 반복돼 액션 클리핑 러너 (clip_actions=100) 로 바꿨다.
_V16_AGENT_CLIP = "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_sym_cfg:WalkKickClipPPORunnerCfg"
for _h in ("H", "H2", "H3"):
    gym.register(
        id=f"Unitree-MX3-WalkKick-V1-6{_h}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": f"{_V16}:RobotV16{_h}EnvCfg",
            "play_env_cfg_entry_point": f"{_V16}:RobotV16DPlayEnvCfg",
            "rsl_rl_cfg_entry_point": _V16_AGENT_CLIP,
        },
    )

# V1-6I (2026-11-24): H + 공 속도 보상에 방향 배율 (σ20°, floor 0.3). I: 가중치 2.5, I2: 3.0. H long model_27500 에서 이어 학습.
for _i in ("I", "I2"):
    gym.register(
        id=f"Unitree-MX3-WalkKick-V1-6{_i}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": f"{_V16}:RobotV16{_i}EnvCfg",
            "play_env_cfg_entry_point": f"{_V16}:RobotV16DPlayEnvCfg",
            "rsl_rl_cfg_entry_point": _V16_AGENT_CLIP,
        },
    )

# V1-6J (2026-11-25): I2 + 골반 roll 벌림 상한 벌점 (J1 35°·−20, J2 35°·−60, J3 45°·−60, J4 25°·−40). I2 model_final 에서 이어 학습.
# J5·J6 (2026-11-25): 같은 벌점을 0 에서 약 500 iteration 동안 올린다 (목표 −5, −10).
# V1-6K (2026-11-25): 각도 여유 (K1·K2), 디딤발 쪽 외력 (K3), 몸 roll 벌점 (K4), 조합 (K5·K6).
# V1-6L (2026-11-26): K5 31599 에서 외력 8·6 N, roll −20·−10 으로 짧게 (조기 종료).
# V1-6Q15/Q17/Q20 (2026-11-26): N1 + 발 정지 마찰 상한 1.5 / 1.7 / 2.0. Q13F: 마찰 1.3 고정 (시험용). QC: 마찰 MX3_FEET_MU 고정 (커리큘럼).
# V1-6N1 (2026-11-26): L3 + 실측 질량 6.5 kg (몸통 +0.5~+1.1 kg). 평가 V1-6D-Play-RealLike-Mass65.
# V1-6R (2026-11-30): QC 34300 + 킥 뒤 기본 자세 전환·토크 벌점 (R1A −0.03, R1B −0.1), 다리 강성 ×0.5~1.0 (R2A), + Dynamixel 곡선 (R2D), 조합 (R12). RL: R1B + R2A 장기학습.
# V1-6S (2026-12-01): 34300 + 스윙 발 높이·발 끌림 벌점, 발 마찰 1.0 고정, 킥 뒤 무릎 부하 균형, R1 (−0.05).
# V1-6S2 (2026-12-01): S 에서 발 높이·끌림 벌점을 킥 구간·차는 발로 좁히고 약 20 배 세게 (S 는 너무 약했다).
# V1-6S2H (2026-12-01): S2 34900 에서 벌점 절반 (킥 성공이 떨어져서).
# V1-6S3 (2026-12-01): 34300 + 공 쪽으로 휘두르는 발이 떠 있으면 보너스 (벌점 방식은 킥을 피하게 만들었다).
# V1-6S3L (2026-12-01): S3 보너스 +1.0, 800 iteration 램프 (S3 는 34900 부터 무너졌다).
# V1-6S4 (2026-12-01): 킥 순간 한 번, 직전 휘두름 최저 발 높이 보너스 (S3·S3L 은 차지 않고 보너스를 받아 무너졌다).
# V1-6S4B (2026-12-02): S4 보너스 +2.0, 목표 발 높이 4 cm (S4 35100 실물에서 발이 걸림).
# V1-6T (2026-12-02): kick_s3_34700 에서 무릎 과부하 방지 (TK), 킥 기울기 안정 (TT), 둘 다 (TKT), + S4 보너스 (TKB), 대조 T0.
# V1-6M (2026-11-26): L3 31800 + 속도·전압 따라 줄어드는 다리 토크 상한 (M1), + 상한 근처 벌점 (M1P), 더 약한 모터 (M1PH).
for _j in ("J1", "J2", "J3", "J4", "J5", "J6", "K1", "K2", "K3", "K4", "K5", "K6", "L1", "L2", "L3",
           "M1", "M1P", "M1PH", "N1", "Q15", "Q17", "Q20", "Q13F", "QC",
           "R1A", "R1B", "R2A", "R2D", "R12", "RL", "S", "S2", "S2H", "S3", "S3L", "S4", "S4B", "T0", "TK", "TT", "TKT", "TKB", "TKB2", "TKB2I"):
    gym.register(
        id=f"Unitree-MX3-WalkKick-V1-6{_j}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": f"{_V16}:RobotV16{_j}EnvCfg",
            "play_env_cfg_entry_point": f"{_V16}:RobotV16DPlayEnvCfg",
            "rsl_rl_cfg_entry_point": _V16_AGENT_CLIP,
        },
    )
