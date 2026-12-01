# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu0p6_long_regate_03-11-18_model_32400.onnx: worst 40.0 %, mean 21.0 %, real_like 17.7 %, low_mu 40.0 %, kick ≥ 95 %, v 3.51 m/s ⚠ kick<95%,ball_speed<85%
