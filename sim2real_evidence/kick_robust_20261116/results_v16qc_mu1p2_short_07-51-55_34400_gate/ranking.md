# MuJoCo gate ranking

trials per cell: 300. Lower is better. Simulation only.

- baseline: worst 89.0 %, mean 31.5 %, real_like 78.3 %, low_mu 89.0 %, kick ≥ 100 %, v 4.55 m/s 
- ckpt_v16qc__mu1p2_short_07-51-55_model_34400.onnx: worst 34.0 %, mean 13.1 %, real_like 12.3 %, low_mu 34.0 %, kick ≥ 64 %, v 3.66 m/s ⚠ kick<95%,ball_speed<85%
