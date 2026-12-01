# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p525_short_model_32300.onnx: worst 52.7 %, mean 31.4 %, real_like 33.0 %, low_mu 52.7 %, kick ≥ 91 %, v 3.85 m/s ⚠ kick<95%,ball_speed<85%
