# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p6_short_model_32300.onnx: worst 40.3 %, mean 23.1 %, real_like 16.7 %, low_mu 40.3 %, kick ≥ 96 %, v 3.62 m/s ⚠ ball_speed<85%
