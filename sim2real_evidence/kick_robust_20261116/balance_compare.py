"""좌우 다리 균형 비교 (2026-12-01).

kick_real_compare 의 dxl_real 조건 (6.5 kg, 11.3 V, 공 0.30 m, 킥 구동 3.0 s, 뒤 기본 자세 4 s) 에서
모델마다 N 회 돌려 좌우 다리 부하가 얼마나 고른지 본다.
- 킥 구간 (0~kick_s): 좌우 관절별 |토크| 평균의 비대칭 = Σ|L−R| / Σ(L+R), 최대 몸 roll
- 기본 자세 구간 (kick_s+0.5 ~): 같은 비대칭, 무릎 L·R 토크, 좌우 발 수직력 비율
사용: python balance_compare.py --mu 1.0 --trials 12 <onnx...>
"""
import argparse, dataclasses, json, os

import numpy as np
import onnxruntime as ort

import kick_real_compare as krc
import mujoco_kick_stress as ks

J = ks.POLICY_JOINTS
PAIRS = [(J.index(n), J.index("r" + n[1:])) for n in J if n.startswith("l_")]


def asym(tau):
    a = np.abs(tau).mean(axis=0)
    L = np.array([a[i] for i, _ in PAIRS]); R = np.array([a[j] for _, j in PAIRS])
    return float(np.abs(L - R).sum() / max((L + R).sum(), 1e-6)), L, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="+")
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--out", default="results_balance_20261201.json")
    a = ap.parse_args()
    sim = ks.Sim(ks.DEFAULT_SCENE)
    real = dataclasses.replace(ks.Cond(), name="real_like", volt=11.1, imu_delay_ms=10.0, hold_s=0.6,
                               cmd_vx=0.20, filter_tau=0.02, mu=0.6, mu_torsion=0.1)
    c = dataclasses.replace(real, name="dxl_real", volt=0.0, dxl=True, dxl_volt=11.3, filter_tau=0.03,
                            mu=a.mu, mu_torsion=a.mu / 6.0, strength=1.0)
    krc.apply_model(sim, base_add_kg=0.8)
    knee_l, knee_r = J.index("l_knee_pitch_joint"), J.index("r_knee_pitch_joint")
    out = []
    for pol in a.policy:
        sess = ort.InferenceSession(pol, providers=["CPUExecutionProvider"])
        m = dict(kick_asym=[], hold_asym=[], knee_l=[], knee_r=[], foot_ratio=[], roll=[], fell=0)
        for i in range(a.trials):
            rows, fell_t = krc.run(sim, sess, c, 1000 + i, 3.0, 4.0, 0.03, ball_x=0.30)
            if fell_t is not None:
                m["fell"] += 1; continue
            k = [r for r in rows if r["t"] < 3.0]
            h = [r for r in rows if r["t"] >= 3.5]
            m["kick_asym"].append(asym(np.array([r["tau"] for r in k]))[0])
            ha, _, _ = asym(np.array([r["tau"] for r in h]))
            m["hold_asym"].append(ha)
            th = np.abs(np.array([r["tau"] for r in h]))
            m["knee_l"].append(th[:, knee_l].mean()); m["knee_r"].append(th[:, knee_r].mean())
            fn = np.array([r["fn"] for r in h])
            m["foot_ratio"].append(float(fn[:, 0].mean() / max(fn.sum(axis=1).mean(), 1e-6)))
            m["roll"].append(max(abs(r["roll"]) for r in k))
        s = {k: float(np.mean(v)) if isinstance(v, list) and v else v for k, v in m.items()}
        s["policy"] = os.path.basename(pol)
        out.append(s)
        print(f"{s['policy']:28s} 넘어짐 {s['fell']}/{a.trials} | 킥 중 좌우 비대칭 {100*s['kick_asym']:.0f}% roll {s['roll']:.0f}° "
              f"| 서 있을 때 비대칭 {100*s['hold_asym']:.0f}% 무릎 L {s['knee_l']:.2f} R {s['knee_r']:.2f} N·m "
              f"발 하중 왼쪽 {100*s['foot_ratio']:.0f}%", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
