# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p45_short_model_32200.onnx: worst 42.3 %, mean 30.9 %, real_like 23.3 %, low_mu 42.3 %, kick ≥ 86 %, v 2.55 m/s ⚠ kick<95%,ball_speed<85%
