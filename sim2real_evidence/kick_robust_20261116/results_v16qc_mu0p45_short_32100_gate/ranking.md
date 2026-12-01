# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p45_short_model_32100.onnx: worst 33.3 %, mean 19.7 %, real_like 13.7 %, low_mu 33.3 %, kick ≥ 94 %, v 3.51 m/s ⚠ kick<95%,ball_speed<85%
