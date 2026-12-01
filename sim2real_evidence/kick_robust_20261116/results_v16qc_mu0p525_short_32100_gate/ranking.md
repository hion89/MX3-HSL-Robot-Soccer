# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p525_short_model_32100.onnx: worst 62.0 %, mean 32.9 %, real_like 44.7 %, low_mu 62.0 %, kick ≥ 93 %, v 3.74 m/s ⚠ kick<95%,ball_speed<85%
