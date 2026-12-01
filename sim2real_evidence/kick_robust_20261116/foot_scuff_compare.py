"""발 끌림 비교 (2026-12-01). 실물 35500 이 "발이 바닥에 걸려" 3/3 넘어진 뒤, MuJoCo 에서 가설 확인.

dxl_real (마찰 1.0, 킥 3.0 s) 에서 킥 구간 (0~2.5 s) 동안 발마다:
발 순서는 ks.FEET (오른쪽, 왼쪽) 다.
- 끌림 거리: 바닥에 닿은 (수직력 > 1 N) 채 수평으로 움직인 거리 합 [cm]
- 빠른 끌림: 닿은 채 수평 속도 > 0.3 m/s 인 시간 [s]
- 스윙 최저 높이: 발이 닿지 않고 수평 속도 > 0.3 m/s 일 때 발 몸체 높이 − 서 있을 때 높이, 최소값 [cm]
사용: python foot_scuff_compare.py <onnx...>
"""
import argparse, dataclasses, json

import numpy as np
import onnxruntime as ort

import kick_real_compare as krc
import mujoco_kick_stress as ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="+")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--out", default="results_foot_scuff_20261201.json")
    a = ap.parse_args()
    sim = ks.Sim(ks.DEFAULT_SCENE)
    real = dataclasses.replace(ks.Cond(), name="real_like", volt=11.1, imu_delay_ms=10.0, hold_s=0.6,
                               cmd_vx=0.20, filter_tau=0.02, mu=0.6, mu_torsion=0.1)
    c = dataclasses.replace(real, name="dxl_real", volt=0.0, dxl=True, dxl_volt=11.3, filter_tau=0.03,
                            mu=a.mu, mu_torsion=a.mu / 6.0, strength=1.0)
    krc.apply_model(sim, base_add_kg=0.8)
    rec = []
    orig = sim.foot_contact

    def patched():
        fn = orig()
        rec.append((sim.d.time, sim.d.xpos[sim.feet].copy(), fn.copy()))
        return fn
    sim.foot_contact = patched
    out = []
    for pol in a.policy:
        sess = ort.InferenceSession(pol, providers=["CPUExecutionProvider"])
        drag, fast, clear = [], [], []
        for i in range(a.trials):
            rec.clear()
            rows, fell_t = krc.run(sim, sess, c, 1000 + i, 3.0, 4.0, 0.03, ball_x=0.30)
            t0 = rec[0][0]
            T = np.array([r[0] - t0 for r in rec]); P = np.array([r[1] for r in rec]); F = np.array([r[2] for r in rec])
            dt = np.diff(T)[:, None]
            v = np.linalg.norm(np.diff(P[:, :, :2], axis=0), axis=2) / np.maximum(dt, 1e-6)   # (n-1, 2)
            on = F[1:] > 1.0
            k = (T[1:] < 2.5)[:, None]
            h0 = P[0, :, 2]
            dr = (on & k) * v * dt
            drag.append(dr.sum(axis=0) * 100)
            fast.append(((on & k & (v > 0.3)) * dt).sum(axis=0))
            sw = (~on) & k & (v > 0.3)
            hz = np.where(sw, P[1:, :, 2] - h0, np.inf)
            clear.append(hz.min(axis=0) * 100)
        d, f, cl = np.mean(drag, 0), np.mean(fast, 0), np.mean(np.where(np.isfinite(clear), clear, np.nan), 0)
        s = dict(policy=pol.split("/")[-1], drag_cm=d.tolist(), fast_drag_s=f.tolist(), min_swing_clear_cm=cl.tolist())
        out.append(s)
        print(f"{s['policy']:26s} 끌림 거리 R {d[0]:.1f} L {d[1]:.1f} cm | 빠른 끌림 R {f[0]:.3f} L {f[1]:.3f} s "
              f"| 스윙 최저 높이 R {cl[0]:+.1f} L {cl[1]:+.1f} cm", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
