"""V1-6RL / V1-6S 장기학습 평가 (PC, 2026-11-30, S 추가 2026-12-01).

python r_long.py [RL|S|S2|S2H] [START] [END]
서버 ~/kick16_runs/{rl,s}_long.sh 가 34300 → 36300 (2000 iteration) 학습한다.
200 iteration 마다 r_sweep.gate 와 같은 평가 (gate 300, push 150, 실물 조건 마찰 1.0·0.6 12 회, 외력 10 N 12 회).
S 는 발 끌림 (foot_scuff_compare.py, 마찰 1.0, 12 회) 도 잰다.
킥 성공 85% 미만이 두 번 연속이면 서버 학습을 멈춘다 (붕괴).
결과: r_long_results.json (RL) / r_long_S_results.json (S), 기록: r_sweep_log.txt.
"""
import json, os, subprocess, sys, time

import r_sweep as rs

_ARGS = sys.argv[1:] if __name__ == "__main__" else []   # t_sweep.py 가 scuff 만 가져갈 때는 인자를 읽지 않는다
CAND = _ARGS[0] if len(_ARGS) > 0 else "RL"
START = int(_ARGS[1]) if len(_ARGS) > 1 else 34500
END = int(_ARGS[2]) if len(_ARGS) > 2 else 36300
CKPTS = list(range(START, END + 1, 200))
TASK = os.environ.get("TASK", CAND)   # 학습 과제 이름 (상태 파일 이름과 다를 때, 예: UL_TKB → TKB)
KICK_MIN = float(os.environ.get("KICK_MIN", "85"))   # 이 값 미만이 두 번 연속이면 학습 중단
RES = os.path.join(rs.HERE, "r_long_results.json" if CAND == "RL" else f"r_long_{CAND}_results.json")


def scuff(c, run, n):
    o = os.path.join(rs.HERE, f"results_v16r_{c}_{run[11:19]}_{n}")
    onnx = os.path.join(o + "_gate/onnx", sorted(os.listdir(o + "_gate/onnx"))[0])
    js = o + "_scuff.json"
    rs.run_py(["foot_scuff_compare.py", onnx, "--out", js], o + "_scuff.log")
    s = json.load(open(js))[0]
    return dict(drag_R=s["drag_cm"][0], drag_L=s["drag_cm"][1], clear_R=s["min_swing_clear_cm"][0],
                clear_L=s["min_swing_clear_cm"][1], fast_R=s["fast_drag_s"][0], fast_L=s["fast_drag_s"][1])


def main():
    res = json.load(open(RES)) if os.path.isfile(RES) else []
    done = {r["n"] for r in res}
    run = next(l.split()[-1] for l in rs.status(CAND) if l.startswith("started"))
    rs.log(f"== {CAND} 장기학습 run {run}")
    bad = 0
    for n in CKPTS:
        if n in done:
            continue
        while rs.ssh(f"test -f {rs.EXP}/{run}/model_{n}.pt")[0] != 0:
            st = rs.status(CAND)
            if any(l.startswith(("done", "aborted")) for l in st):
                break
            time.sleep(60)
        if rs.ssh(f"test -f {rs.EXP}/{run}/model_{n}.pt")[0] != 0:
            rs.log(f"  {CAND} {n}: 체크포인트 없음"); continue
        time.sleep(20)
        try:
            r = rs.gate(CAND, run, n)
            if CAND != "RL":
                r.update(scuff(CAND, run, n))
                rs.log(f"  {CAND} {n}: 끌림 R {r['drag_R']:.1f} L {r['drag_L']:.1f} cm, 스윙 최저 R {r['clear_R']:+.1f} L {r['clear_L']:+.1f} cm")
        except Exception as e:
            rs.log(f"  {CAND} {n}: 평가 오류 {e!r}"); continue
        res.append(r)
        json.dump(res, open(RES, "w"), indent=1)
        bad = bad + 1 if r["kick"] < KICK_MIN else 0
        if bad >= 2:
            rs.log(f"  {CAND}: 킥 성공 {KICK_MIN:.0f}% 미만 두 번 연속 - 학습 중단")
            rs.ssh(f"pkill -INT -f 'scripts/rsl_rl/[t]rain.py --task Unitree-MX3-WalkKick-V1-6{TASK} '")
            break
    rs.log(f"{CAND}_LONG_DONE")


if __name__ == "__main__":
    main()
