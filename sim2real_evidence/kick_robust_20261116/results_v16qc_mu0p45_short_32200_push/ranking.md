# MuJoCo gate ranking

trials per cell: 150. Lower is better. Simulation only.

- baseline: worst 90.0 %, mean 38.1 %, real_like -1.0 %, low_mu -1.0 %, kick ≥ 100 %, v 4.34 m/s 
- ckpt_v16qc__mu0p45_short_model_32200.onnx: worst 29.3 %, mean 18.9 %, real_like -1.0 %, low_mu -1.0 %, kick ≥ 93 %, v 3.15 m/s ⚠ kick<95%,ball_speed<85%
