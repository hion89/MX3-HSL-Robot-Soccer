# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p6_short_model_32100.onnx: worst 41.0 %, mean 22.5 %, real_like 17.7 %, low_mu 41.0 %, kick ≥ 89 %, v 3.35 m/s ⚠ kick<95%,ball_speed<85%
