"""두 모델 1:1 비교 (2026-12-01): 실물 조건 (dxl_real, 6.5 kg, 공 0.30 m, 킥 3.0 s 뒤 기본 자세 4 s) 을 넓혀 돌린다.
- 마찰 0.45 / 0.6 / 1.0 / 1.3 (24 회)
- 전압 10.5 V (마찰 1.0, 24 회)
- 킥 중 무작위 외력 10 / 15 N (마찰 1.0, 24 회)
- 실제 공 거리 0.20 / 0.25 / 0.35 / 0.40 m, 정책에는 0.30 m (마찰 1.0, 16 회)
사용: python head2head.py <onnx> --out results_h2h_<이름>.json
"""
import argparse, dataclasses, json

import numpy as np
import onnxruntime as ort

import kick_real_compare as krc
import mujoco_kick_stress as ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sim = ks.Sim(ks.DEFAULT_SCENE)
    real = dataclasses.replace(ks.Cond(), name="real_like", volt=11.1, imu_delay_ms=10.0, hold_s=0.6,
                               cmd_vx=0.20, filter_tau=0.02, mu=0.6, mu_torsion=0.1)
    dr = dataclasses.replace(real, name="dxl_real", volt=0.0, dxl=True, dxl_volt=11.3, filter_tau=0.03, strength=1.0)
    mu = lambda m: dataclasses.replace(dr, mu=m, mu_torsion=m / 6.0)
    conds = [(f"mu{m:g}", mu(m), 0.0, None, 24) for m in (0.45, 0.6, 1.0, 1.3)]
    conds += [("10.5V", dataclasses.replace(mu(1.0), dxl_volt=10.5), 0.0, None, 24)]
    conds += [(f"push{n}N", mu(1.0), float(n), None, 24) for n in (10, 15)]
    conds += [(f"ball{b:.2f}", mu(1.0), 0.0, b, 16) for b in (0.20, 0.25, 0.35, 0.40)]
    krc.apply_model(sim, base_add_kg=0.8)
    sess = ort.InferenceSession(a.policy, providers=["CPUExecutionProvider"])
    out = []
    for name, c, rN, tb, n in conds:
        res = []
        for i in range(n):
            rows, fell_t = krc.run(sim, sess, c, 1000 + i, 3.0, 4.0, 0.03, ball_x=0.30, rand_N=rN, true_ball_x=tb)
            res.append(krc.summarize(rows, fell_t, 3.0))
        s = dict(cond=name, fell=float(np.mean([r["fell"] for r in res])),
                 vball=float(np.mean([r["vball_max"] for r in res])),
                 hit=float(np.mean([r["vball_max"] > 0.8 for r in res])),
                 roll=float(np.mean([r["roll_max"] for r in res])))
        out.append(s)
        print(f"{name:9s} 넘어짐 {100*s['fell']:3.0f}% 공 {s['vball']:.2f} m/s 맞힘 {100*s['hit']:3.0f}% roll {s['roll']:.0f}°", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
