"""V1-6RL 장기학습 평가 (PC, 2026-11-30).

서버 ~/kick16_runs/rl_long.sh 가 R1B+R2A 를 34300 → 36300 (2000 iteration) 학습한다.
200 iteration 마다 r_sweep.gate 와 같은 평가 (gate 300, push 150, 실물 조건 마찰 1.0·0.6 12 회, 외력 10 N 12 회).
킥 성공 85% 미만이 두 번 연속이면 서버 학습을 멈춘다 (붕괴).
결과: r_long_results.json, 기록: r_sweep_log.txt.
"""
import json, os, time

import r_sweep as rs

CKPTS = list(range(34500, 36301, 200))
RES = os.path.join(rs.HERE, "r_long_results.json")


def main():
    res = json.load(open(RES)) if os.path.isfile(RES) else []
    done = {r["n"] for r in res}
    run = next(l.split()[-1] for l in rs.status("RL") if l.startswith("started"))
    rs.log(f"== RL 장기학습 run {run}")
    bad = 0
    for n in CKPTS:
        if n in done:
            continue
        while rs.ssh(f"test -f {rs.EXP}/{run}/model_{n}.pt")[0] != 0:
            st = rs.status("RL")
            if any(l.startswith("done") for l in st):
                break
            time.sleep(60)
        if rs.ssh(f"test -f {rs.EXP}/{run}/model_{n}.pt")[0] != 0:
            rs.log(f"  RL {n}: 체크포인트 없음"); continue
        time.sleep(20)
        try:
            r = rs.gate("RL", run, n)
        except Exception as e:
            rs.log(f"  RL {n}: 평가 오류 {e!r}"); continue
        res.append(r)
        json.dump(res, open(RES, "w"), indent=1)
        bad = bad + 1 if r["kick"] < 85 else 0
        if bad >= 2:
            rs.log("  RL: 킥 성공 85% 미만 두 번 연속 — 학습 중단")
            rs.ssh("pkill -INT -f 'scripts/rsl_rl/[t]rain.py --task Unitree-MX3-WalkKick-V1-6RL '")
            break
    rs.log("RL_LONG_DONE")


if __name__ == "__main__":
    main()
