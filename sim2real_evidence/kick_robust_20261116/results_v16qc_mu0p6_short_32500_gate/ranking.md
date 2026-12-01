# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p6_short_model_32500.onnx: worst 58.3 %, mean 33.7 %, real_like 38.0 %, low_mu 58.3 %, kick ≥ 93 %, v 3.73 m/s ⚠ kick<95%,ball_speed<85%
