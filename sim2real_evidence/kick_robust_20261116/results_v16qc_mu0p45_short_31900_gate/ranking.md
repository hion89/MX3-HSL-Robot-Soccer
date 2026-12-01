# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p45_short_model_31900.onnx: worst 42.3 %, mean 28.4 %, real_like 22.7 %, low_mu 42.3 %, kick ≥ 93 %, v 3.39 m/s ⚠ kick<95%,ball_speed<85%
