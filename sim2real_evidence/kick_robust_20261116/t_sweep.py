"""V1-6T 탐색 평가 (PC, 2026-12-02). 서버 ~/kick16_runs/t_sweep.sh 가 S3 model_34700 에서 후보마다 500 iteration 학습한다.
후보: T0 (대조), TK (무릎 과부하 −0.1), TT (기울기 −2.0), TKT (둘 다), TKB (둘 다 + S4 킥 순간 보너스 +0.5).
체크포인트 34900, 35100 을 r_sweep.gate 와 같은 방식 + 발 끌림 (r_long.scuff) 으로 평가한다.
결과: t_sweep_results.json, 기록: r_sweep_log.txt.
"""
import json, os, sys, time

import r_sweep as rs
from r_long import scuff

CANDS = sys.argv[1:] or ["T0", "TK", "TT", "TKT", "TKB"]
CKPTS = [int(x) for x in os.environ.get("CKPTS", "34900,35100").split(",")]   # U 탐색 (34300 시작) 은 CKPTS=34500,34700
RES = os.path.join(rs.HERE, "t_sweep_results.json")


def main():
    res = json.load(open(RES)) if os.path.isfile(RES) else []
    done = {(r["cand"], r["n"]) for r in res}
    rs.log(f"V1-6T/U 탐색 평가 시작 {CANDS} {CKPTS}")
    for c in CANDS:
        while True:
            st = rs.status(c)
            run = next((l.split()[-1] for l in st if l.startswith("started")), None)
            if run or any(l.startswith("failed") for l in st):
                break
            time.sleep(60)
        if not run:
            rs.log(f"{c}: 학습 실패 - 건너뜀"); continue
        rs.log(f"== {c} run {run}")
        for n in CKPTS:
            if (c, n) in done:
                continue
            path = f"{rs.EXP}/{run}/model_{n}.pt"
            while rs.ssh(f"test -f {path}")[0] != 0:
                if any(l.startswith("done") for l in rs.status(c)):
                    break
                time.sleep(60)
            if rs.ssh(f"test -f {path}")[0] != 0:
                rs.log(f"  {c} {n}: 체크포인트 없음"); continue
            time.sleep(20)
            try:
                r = rs.gate(c, run, n)
                r.update(scuff(c, run, n))
                rs.log(f"  {c} {n}: 끌림 R {r['drag_R']:.1f} L {r['drag_L']:.1f} cm, 스윙 최저 R {r['clear_R']:+.1f} L {r['clear_L']:+.1f} cm")
            except Exception as e:
                rs.log(f"  {c} {n}: 평가 오류 {e!r}"); continue
            res.append(r)
            json.dump(res, open(RES, "w"), indent=1)
    rs.log("T_SWEEP_DONE")


if __name__ == "__main__":
    main()
