# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p6_long_regate_03-11-18_model_33000.onnx: worst 34.7 %, mean 19.6 %, real_like 11.7 %, low_mu 34.7 %, kick ≥ 92 %, v 3.63 m/s ⚠ kick<95%,ball_speed<85%
