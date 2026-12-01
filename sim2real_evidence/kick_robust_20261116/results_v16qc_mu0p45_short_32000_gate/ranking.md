# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p45_short_model_32000.onnx: worst 28.0 %, mean 17.6 %, real_like 8.0 %, low_mu 28.0 %, kick ≥ 92 %, v 3.50 m/s ⚠ kick<95%,ball_speed<85%
