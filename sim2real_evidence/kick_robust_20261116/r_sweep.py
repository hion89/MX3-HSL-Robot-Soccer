"""V1-6R 계수 탐색 평가 (PC 에서 실행, 2026-11-30).

서버 ~/kick16_runs/r_sweep.sh 가 후보 (R1A R1B R2A R2D R12) 를 차례로 500 iteration 학습한다 (QC 1.0 model_34300 시작).
체크포인트 (34400~34800) 가 나올 때마다 MuJoCo 로 평가한다.
- gate_checkpoints 일반 300 회, push 150 회
- dxl_real (실물 조건) 마찰 1.0·0.6, 킥 구동 3.0 s 뒤 기본 자세 4 s: 넘어짐, 공 속도, 기본 자세 무릎 토크
- 킥 중 무작위 외력 10 N (마찰 1.0)
기록: r_sweep_log.txt, 결과: r_sweep_results.json (이 폴더).
"""
import csv, json, os, shutil, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:/Users/jes/Desktop/isaac_ws/sim2real_evidence/.mujoco_env/Scripts/python.exe"
CK_DIR = r"C:/Users/jes/Desktop/isaac_ws/sim2real_evidence/kick_robust_20261116/ckpt_v16r"
KEY = os.path.expanduser("~/.ssh/claude_isaac_server_ed25519")
HOST = "bami122@163.180.145.122"
SSH = ["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
EXP = "isaac_ws/unitree_rl_lab_kick16/logs/rsl_rl/unitree_mx3_walkkick_v1_6r"
CANDS = ["R1A", "R1B", "R2A", "R2D", "R12"]
CKPTS = [34400, 34500, 34600, 34700, 34800]
LOG = os.path.join(HERE, "r_sweep_log.txt")
RES = os.path.join(HERE, "r_sweep_results.json")


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ssh(cmd, timeout=60):
    for _ in range(5):
        try:
            r = subprocess.run(SSH + [HOST, cmd], capture_output=True, text=True, timeout=timeout)
            if r.returncode != 255:
                return r.returncode, r.stdout
        except subprocess.TimeoutExpired:
            pass
        time.sleep(30)
    return 255, ""


def status(c):
    return ssh(f"cat ~/kick16_runs/r/{c}.status 2>/dev/null")[1].splitlines()


def run_py(args, logf):
    with open(logf, "w") as f:
        subprocess.run([PY] + args, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)


def gate(c, run_dir, n):
    os.makedirs(CK_DIR, exist_ok=True)
    local = os.path.join(CK_DIR, f"{c}_{run_dir[11:19]}_model_{n}.pt")
    subprocess.run(["scp", "-q", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                    f"{HOST}:{EXP}/{run_dir}/model_{n}.pt", local], timeout=300)
    o = os.path.join(HERE, f"results_v16r_{c}_{run_dir[11:19]}_{n}")
    for suf in ("_gate", "_push", "_dxl", "_rp"):
        shutil.rmtree(o + suf, ignore_errors=True)
    run_py(["gate_checkpoints.py", "--ckpt", local, "--trials", "300", "--out", o + "_gate"], o + "_gate.log")
    run_py(["gate_checkpoints.py", "--ckpt", local, "--trials", "150", "--suite", "push", "--out", o + "_push"], o + "_push.log")
    onnx = os.path.join(o + "_gate/onnx", sorted(os.listdir(o + "_gate/onnx"))[0])
    base = ["kick_real_compare.py", "--dxl-real", "--strength", "1.0", "--kick-s", "3.0", "--policy", onnx]
    run_py(base + ["--trials", "12", "--mu", "1.0", "--mu", "0.6", "--after-s", "4.0", "--out", o + "_dxl"], o + "_dxl.log")
    run_py(base + ["--trials", "12", "--mu", "1.0", "--rand-push", "10", "--out", o + "_rp"], o + "_rp.log")
    g = [r for r in csv.DictReader(open(o + "_gate/ranking.csv")) if r["policy"] != "baseline"][0]
    p = [r for r in csv.DictReader(open(o + "_push/ranking.csv")) if r["policy"] != "baseline"][0]
    dx = {d["cond"]: d for d in json.load(open(o + "_dxl/summary.json"))}
    rp = json.load(open(o + "_rp/summary.json"))[0]
    d1, d6 = dx["dxl_real_mu1"], dx["dxl_real_mu0.6"]
    r = dict(cand=c, n=n, run=run_dir, kick=float(g["min_kick"]), v=float(g["v_nominal"]),
             real_like=float(g["real_like"]), low_mu=float(g["real_like_low_mu"]), mean_fall=float(g["mean_fall"]),
             push_mean=float(p["mean_fall"]),
             dxl1_fall=d1["fell"], dxl1_v=d1["vball_max"], dxl6_fall=d6["fell"], dxl6_v=d6["vball_max"],
             hold_knee=(d1["hold_knee_tau"] + d6["hold_knee_tau"]) / 2, hold_knee_sat=(d1["hold_knee_sat"] + d6["hold_knee_sat"]) / 2,
             hold_tau2=(d1["hold_leg_tau2"] + d6["hold_leg_tau2"]) / 2,
             roll=d1["roll_max"], sup_sat=d1["support_hip_roll_sat95_frac"], rp10_fall=rp["fell"])
    log(f"  {c} {n}: kick {r['kick']:.0f}% v {r['v']:.2f} real_like {r['real_like']:.1f}% lowmu {r['low_mu']:.0f}% "
        f"push {r['push_mean']:.1f}% | dxl1 fall {100*r['dxl1_fall']:.0f}% v {r['dxl1_v']:.2f} dxl0.6 fall {100*r['dxl6_fall']:.0f}% "
        f"| hold knee {r['hold_knee']:.2f} Nm sat {100*r['hold_knee_sat']:.0f}% tau2 {r['hold_tau2']:.1f} "
        f"| roll {r['roll']:.0f} supsat {100*r['sup_sat']:.0f}% | rp10 fall {100*r['rp10_fall']:.0f}%")
    return r


def main():
    res = json.load(open(RES)) if os.path.isfile(RES) else []
    done = {(r["cand"], r["n"]) for r in res}
    log("V1-6R 평가 시작" + (f" (이어서, {len(done)} 개 완료)" if done else ""))
    for c in CANDS:
        while True:
            st = status(c)
            run = next((l.split()[-1] for l in st if l.startswith("started")), None)
            if run or any(l.startswith("failed") for l in st):
                break
            time.sleep(60)
        if not run:
            log(f"{c}: 학습 실패 — 건너뜀"); continue
        log(f"== {c} run {run}")
        for n in CKPTS:
            if (c, n) in done:
                continue
            while ssh(f"test -f {EXP}/{run}/model_{n}.pt")[0] != 0:
                st = status(c)
                if any(l.startswith("done") for l in st) and ssh(f"test -f {EXP}/{run}/model_{n}.pt")[0] != 0:
                    break
                time.sleep(60)
            if ssh(f"test -f {EXP}/{run}/model_{n}.pt")[0] != 0:
                log(f"  {c} {n}: 체크포인트 없음"); continue
            time.sleep(20)
            try:
                r = gate(c, run, n)
            except Exception as e:
                log(f"  {c} {n}: 평가 오류 {e!r}"); continue
            res.append(r)
            json.dump(res, open(RES, "w"), indent=1)
    log("R_SWEEP_DONE")


if __name__ == "__main__":
    main()
