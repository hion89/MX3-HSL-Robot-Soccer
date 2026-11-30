"""V1-6R 상위 후보 재평가 + 기준 34300 (같은 평가 방식, 2026-11-30).

탐색 평가(r_sweep.py)는 실물 조건 12 회라 흔들림이 크다. 상위 후보와 기준 34300 을
실물 조건 마찰 1.0·0.6 각 24 회, 무작위 외력 10 N 24 회로 다시 평가한다.
일반 gate 300 회, push 150 회는 그대로.
결과: r_ref_results.json, 기록: r_sweep_log.txt 에 이어 쓴다.
"""
import csv, json, os, shutil, sys

from r_sweep import HERE, run_py, log

CK = r"C:/Users/jes/Desktop/isaac_ws/sim2real_evidence/kick_robust_20261116"
TARGETS = [
    ("REF34300", CK + "/ckpt_v16qc/mu1_short_07-24-41_model_34300.pt"),
    ("R1B_34500", CK + "/ckpt_v16r/R1B_17-03-47_model_34500.pt"),
    ("R2D_34400", CK + "/ckpt_v16r/R2D_17-57-34_model_34400.pt"),
    ("R2A_34600", CK + "/ckpt_v16r/R2A_17-30-51_model_34600.pt"),
    ("R2A_34400", CK + "/ckpt_v16r/R2A_17-30-51_model_34400.pt"),
]
RES = os.path.join(HERE, "r_ref_results.json")
N = 24


def evaluate(tag, ckpt, n=N):
    o = os.path.join(HERE, f"results_v16r_ref_{tag}")
    for suf in ("_gate", "_push", "_dxl", "_rp"):
        shutil.rmtree(o + suf, ignore_errors=True)
    run_py(["gate_checkpoints.py", "--ckpt", ckpt, "--trials", "300", "--out", o + "_gate"], o + "_gate.log")
    run_py(["gate_checkpoints.py", "--ckpt", ckpt, "--trials", "150", "--suite", "push", "--out", o + "_push"], o + "_push.log")
    onnx = os.path.join(o + "_gate/onnx", sorted(os.listdir(o + "_gate/onnx"))[0])
    base = ["kick_real_compare.py", "--dxl-real", "--strength", "1.0", "--kick-s", "3.0", "--policy", onnx]
    run_py(base + ["--trials", str(n), "--mu", "1.0", "--mu", "0.6", "--after-s", "4.0", "--out", o + "_dxl"], o + "_dxl.log")
    run_py(base + ["--trials", str(n), "--mu", "1.0", "--rand-push", "10", "--out", o + "_rp"], o + "_rp.log")
    g = [r for r in csv.DictReader(open(o + "_gate/ranking.csv")) if r["policy"] != "baseline"][0]
    p = [r for r in csv.DictReader(open(o + "_push/ranking.csv")) if r["policy"] != "baseline"][0]
    dx = {d["cond"]: d for d in json.load(open(o + "_dxl/summary.json"))}
    rp = json.load(open(o + "_rp/summary.json"))[0]
    d1, d6 = dx["dxl_real_mu1"], dx["dxl_real_mu0.6"]
    r = dict(tag=tag, ckpt=ckpt, onnx=onnx, kick=float(g["min_kick"]), v=float(g["v_nominal"]),
             real_like=float(g["real_like"]), low_mu=float(g["real_like_low_mu"]), push_mean=float(p["mean_fall"]),
             dxl1_fall=d1["fell"], dxl1_v=d1["vball_max"], dxl6_fall=d6["fell"], dxl6_v=d6["vball_max"],
             hold_knee1=d1["hold_knee_tau"], hold_sat1=d1["hold_knee_sat"],
             roll=d1["roll_max"], rp10_fall=rp["fell"], rp10_v=rp["vball_max"])
    log(f"  REF {tag}: kick {r['kick']:.0f}% v {r['v']:.2f} real_like {r['real_like']:.1f}% lowmu {r['low_mu']:.0f}% "
        f"push {r['push_mean']:.1f}% | dxl1 fall {100*r['dxl1_fall']:.0f}% v {r['dxl1_v']:.2f} "
        f"dxl0.6 fall {100*r['dxl6_fall']:.0f}% v {r['dxl6_v']:.2f} | hold knee {r['hold_knee1']:.2f} Nm "
        f"sat {100*r['hold_sat1']:.0f}% | roll {r['roll']:.0f} | rp10 fall {100*r['rp10_fall']:.0f}% v {r['rp10_v']:.2f}")
    return r


def main():
    sel = sys.argv[1:] or [t for t, _ in TARGETS]
    res = json.load(open(RES)) if os.path.isfile(RES) else []
    done = {r["tag"] for r in res}
    log(f"V1-6R 재평가 시작 ({N} 회)")
    for tag, ck in TARGETS + [(a.split("=")[0], a.split("=")[1]) for a in sel if "=" in a]:
        if tag not in sel and not any(a.startswith(tag + "=") for a in sel) or tag in done:
            continue
        res.append(evaluate(tag, ck))
        json.dump(res, open(RES, "w"), indent=1)
    log("R_REF_DONE")


if __name__ == "__main__":
    main()
