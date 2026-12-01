# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu1p2_long_08-20-32_model_34700.onnx: worst 100.0 %, mean 100.0 %, real_like 100.0 %, low_mu 100.0 %, kick ≥ 29 %, v 0.84 m/s ⚠ kick<95%,ball_speed<85%
