#!/usr/bin/env bash
# V1-6R 계수 탐색 (서버 ~/kick16_runs/r_sweep.sh). QC 1.0 model_34300 에서 후보마다 500 iteration, 마찰 1.0 고정.
# 상태: ~/kick16_runs/r/<후보>.status ("started HH:MM:SS run DIR" / "done ... rc=" / "failed")
source ~/anaconda3/etc/profile.d/conda.sh; conda activate env_kick16
mkdir -p ~/kick16_runs/r
cd ~/isaac_ws && git pull --ff-only -q
cd ~/isaac_ws/unitree_rl_lab_kick16
export PYTHONPATH=$HOME/isaac_ws/unitree_rl_lab_kick16/source/unitree_rl_lab:$PYTHONPATH
export MX3_FEET_MU=1.0
E=unitree_mx3_walkkick_v1_6r
mkdir -p logs/rsl_rl/$E/init_qc10_34300
cp -n logs/rsl_rl/unitree_mx3_walkkick_v1_6qc/2026-11-27_07-24-41_qc_mu1_short/model_34300.pt logs/rsl_rl/$E/init_qc10_34300/
for C in ${@:-R1A R1B R2A R2D R12}; do
  ST=~/kick16_runs/r/$C.status; : > $ST; git -C ~/isaac_ws log --oneline -1 >> $ST
  while pgrep -f "scripts/rsl_rl/[t]rain.py" >/dev/null; do sleep 30; done
  RN=r_$(echo $C | tr A-Z a-z)
  for try in 1 2 3; do
    L=~/kick16_runs/r/${C}_try$try.log
    ~/IsaacLab/isaaclab.sh -p scripts/rsl_rl/train.py --task Unitree-MX3-WalkKick-V1-6$C --experiment_name $E \
      --num_envs 8192 --max_iterations 500 --seed 42 --device cuda:0 --logger tensorboard --headless \
      --run_name $RN --resume --load_run init_qc10_34300 --checkpoint model_34300.pt > $L 2>&1 &
    pid=$! ok=0
    for i in $(seq 60); do sleep 10; grep -q "Learning iteration" $L && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; done
    if [ $ok = 1 ]; then
      R=$(ls -d logs/rsl_rl/$E/2026-*_$RN | tail -1)
      echo "started $(date +%T) run $(basename $R)" >> $ST
      wait $pid; echo "done $(date +%T) rc=$?" >> $ST; break
    fi
    echo "try$try no first iteration $(date +%T)" >> $ST
    grep -v "omni.usd\|shaderDefUtils" $L | grep -A14 Traceback | head -18 >> $ST
    pkill -9 -f "python scripts/rsl_rl/[t]rain.py --task Unitree-MX3-WalkKick-V1-6$C "; sleep 15
    [ $try = 3 ] && echo "failed" >> $ST
  done
done
echo SWEEP_DONE > ~/kick16_runs/r/ALL.status
