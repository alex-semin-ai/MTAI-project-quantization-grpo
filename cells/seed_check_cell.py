# SEED CHECK. Validates the START model once for each vLLM seed in SEEDS, 45 games per seed, with the exact weights, nothing is trained. One code cell, run it after the cell "prepare the command".
# Why. The GRPO runs of seed 1 started from a policy that behaved very differently at update 0 (0.07 stages, answers of 3.5 tokens) than the runs of seed 0 (2.6 stages, answers of 12 tokens),
# with the same start weights. This cell tells whether only seed 1 does that or every seed except 0, and which numbers move with it.
# Each pass starts verl-agent with the settings of the run and trainer.val_only (the same command as step 1), changes only the vLLM seed (+actor_rollout_ref.rollout.seed=S, the seed 0 pass has no
# such key, as in the runs of seed 0) and writes an archive of its answers. The archive gives the mean answer length, the share of very short answers, the share of the most common answer
# and the mean log-probability of the sampled tokens. With correct sampling the mean of minus that log-probability is about the entropy of the policy (about 0.9 here). A much smaller value
# means that the sampler picks the most likely tokens almost every time.
# A pass takes about 7 minutes (the setup of verl-agent and vLLM, 45 games of 150 steps). 8 seeds take about one hour.
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/kaggle/working/grpo")
import preflight
import export_results as ex
import cell_progress
import archive_io

SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]       # vLLM seeds. 0 is the default of the runs of seed 0 (the key is not set), the others add +actor_rollout_ref.rollout.seed=S
EXPECTED_STAGES = 2.80                 # the start model with the protocol of the run (45 games). One pass has a standard error of about 0.15.
SHORT_ANSWER = 4                       # answers with at most this many tokens count as short ("act up" and the end token)
PASS_MINUTES = 20                      # a pass that takes longer is stopped
assert MODE == "real", f"FAILED MODE is {MODE}, the validation of the run has 135 elements only in the real mode, set MODE to real in the settings cell and run the settings and prepare cells again"
CHECK_NAME = f"seedcheck_{MODEL_KEY}"
WORK = os.path.dirname(os.path.dirname(CKPT))                        # /kaggle/working
CHECK_DIR = os.path.join(os.path.dirname(RUN_DIR), CHECK_NAME)
_try = 1
while os.path.exists(CHECK_DIR) and os.listdir(CHECK_DIR):          # nothing is deleted, a second attempt gets a new folder
    _try += 1
    CHECK_DIR = os.path.join(os.path.dirname(RUN_DIR), f"{CHECK_NAME}_try{_try}")
YAML = "/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml"
os.makedirs(CHECK_DIR, exist_ok=True)


def key_of(a):
    return a.lstrip("+~").split("=", 1)[0]


REPLACED = {"env.seed", "actor_rollout_ref.rollout.seed", "trainer.experiment_name", "trainer.default_local_dir", "trainer.resume_mode", "trainer.save_freq", "trainer.test_freq", "trainer.total_epochs", "trainer.logger",
            "trainer.val_before_train", "trainer.val_only"}
base_args = [a for a in args if key_of(a) not in REPLACED] + [
    f"trainer.experiment_name={CHECK_NAME}", f"trainer.default_local_dir={WORK}/ckpt_{CHECK_NAME}", "trainer.resume_mode=disable",
    "trainer.save_freq=-1", "trainer.test_freq=-1", "trainer.total_epochs=1", "trainer.logger=['console']",
    "trainer.val_before_train=True", "trainer.val_only=True",
    "env.seed=0",                                                   # the maps are the same in every pass, only the vLLM seed changes
]
base_args, problems = preflight.check_overrides(base_args, YAML, optional=OPTIONAL_KEYS)
assert not problems, "FAILED the settings do not fit the config of verl-agent. " + " | ".join(problems)


def command_for(seed):
    return [VPY, "-m", "verl.trainer.main_ppo"] + base_args + ([f"+actor_rollout_ref.rollout.seed={seed}"] if seed != 0 else [])


def env_for(seed):
    return dict(env, CRAFTAX_SKIP_UPDATES="0", CRAFTAX_STATS_FILE=f"{CHECK_DIR}/stats_s{seed}.csv", CRAFTAX_GAMES_FILE=f"{CHECK_DIR}/games_s{seed}.csv", CRAFTAX_PROGRESS_FILE=f"{CHECK_DIR}/progress_s{seed}.json",
                CRAFTAX_EVENTS_FILE=f"{CHECK_DIR}/events_s{seed}.log", TENSORBOARD_DIR=f"{CHECK_DIR}/tb/verl_s{seed}", CRAFTAX_TB_DIR="", STEP_TIMER_DIR=f"{CHECK_DIR}/timing_s{seed}",
                QSAMPLER="off", QSAMPLER_ARCHIVE_DIR=f"{CHECK_DIR}/archive_s{seed}", QSAMPLER_LOG=f"{CHECK_DIR}/qsampler_s{seed}.jsonl", QSAMPLER_LOGRHO_FILE="", QSAMPLER_TIS="0")


def archive_numbers(folder):
    """Numbers of the answers of one pass, from its archive."""
    files = sorted(f for f in os.listdir(folder) if f.endswith(".npz")) if os.path.isdir(folder) else []
    if not files:
        return None
    a = archive_io.load_archive(os.path.join(folder, files[0]))
    idx = [i for i in range(a.n) if a.active[i]]
    lens = np.array([len(a.response(i)) for i in idx], dtype=float)
    first = {}
    for i in idx:
        key = tuple(int(t) for t in a.response(i)[:SHORT_ANSWER])
        first[key] = first.get(key, 0) + 1
    lps = np.concatenate([a.rollout_lp(i) for i in idx]) if idx else np.zeros(0)
    lps = lps[~np.isnan(lps)]
    return {"rows": len(idx), "mean_answer_len": float(lens.mean()) if len(lens) else float("nan"), "share_short": float((lens <= SHORT_ANSWER).mean()) if len(lens) else float("nan"),
            "top_answer_share": max(first.values()) / len(idx) if idx else float("nan"), "mean_minus_logprob": float(-lps.mean()) if len(lps) else float("nan")}


def stats_numbers(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["tag"] == "val"]
    if not rows:
        return None
    r = rows[-1]
    return {"games": int(float(r["games"])), "mean_stages": float(r["mean_stages"]), "team_return": float(r["mean_team_return"]),
            "stage1_rate": float(r.get("stage1_rate") or 0), "stage2_rate": float(r.get("stage2_rate") or 0)}


MON = cell_progress.Monitor("seed check of the start model", CHECK_DIR, ["start", "passes", "summary", "zip"], progress_path=f"{CHECK_DIR}/progress.json")
print("seeds", SEEDS, "| validation elements", VAL_ELEMENTS, "| model", MODEL_DIR, "| files in", CHECK_DIR)
results = {}
if not globals().get("SEED_CHECK_DRY_RUN", False):
    MON.start()
    MON.set_stage(1, "passes")
    for n, seed in enumerate(SEEDS, 1):
        ex.cleanup_processes(VENV)                                   # a process of the pass before would hold the GPUs and the ports
        log_path = f"{CHECK_DIR}/run_s{seed}.log"
        with open(log_path, "w") as log:
            proc = subprocess.Popen(command_for(seed), cwd="/tmp/verl-agent", env=env_for(seed), stdout=log, stderr=subprocess.STDOUT, text=True)
            t0 = time.time()
            try:
                while proc.poll() is None:
                    time.sleep(5)
                    MON.set_text(f"seed {seed} ({n} of {len(SEEDS)}) | {(time.time() - t0) / 60:4.1f} min")
                    if time.time() - t0 > PASS_MINUTES * 60:
                        proc.terminate()
                        print(f"seed {seed} STOPPED after {PASS_MINUTES} minutes")
                        break
            except KeyboardInterrupt:
                proc.terminate()
                print("stopped by hand")
                break
        sn, an = stats_numbers(f"{CHECK_DIR}/stats_s{seed}.csv"), archive_numbers(f"{CHECK_DIR}/archive_s{seed}")
        results[seed] = {"exit": proc.returncode, "minutes": round((time.time() - t0) / 60, 1), "stats": sn, "answers": an}
        if sn and an:
            print(f"seed {seed} | exit {proc.returncode} | {results[seed]['minutes']} min | games {sn['games']} | mean stages {sn['mean_stages']:.3f} | team return {sn['team_return']:.2f} | stage 1 rate {sn['stage1_rate']:.2f} | "
                  f"answer length {an['mean_answer_len']:.1f} | short answers {an['share_short']:.2f} | most common answer {an['top_answer_share']:.2f} | -mean logprob {an['mean_minus_logprob']:.3f}")
        else:
            print(f"seed {seed} | exit {proc.returncode} | no result. The tail of the log")
            print(subprocess.run(f"tail -n 30 {log_path} | cut -c1-300", shell=True, capture_output=True, text=True).stdout)
    ex.cleanup_processes(VENV)

    MON.set_stage(2, "summary")
    ok_seeds = [s for s, r in results.items() if r["stats"] and r["answers"]]
    print("\nSUMMARY of the seed check (the start model, 45 games per seed, exact weights, the same 15 maps)")
    print("| seed | mean stages | team return | answer length | short answers | most common answer | -mean logprob |")
    print("|---|---|---|---|---|---|---|")
    for s in ok_seeds:
        sn, an = results[s]["stats"], results[s]["answers"]
        print(f"| {s} | {sn['mean_stages']:.3f} | {sn['team_return']:.2f} | {an['mean_answer_len']:.1f} | {an['share_short']:.2f} | {an['top_answer_share']:.2f} | {an['mean_minus_logprob']:.3f} |")
    if ok_seeds:
        st = np.array([results[s]["stats"]["mean_stages"] for s in ok_seeds])
        low = [s for s in ok_seeds if results[s]["stats"]["mean_stages"] < EXPECTED_STAGES - 3 * 0.15 * 3]       # more than 9 standard errors below the expected value, not a chance difference
        print(f"stages over {len(ok_seeds)} seeds | mean {st.mean():.2f} | sd {st.std(ddof=1) if len(st) > 1 else 0:.2f} | min {st.min():.2f} | max {st.max():.2f} | the start model of the classic runner had {EXPECTED_STAGES}")
        print("seeds that are far below the expected value (broken sampling)", low if low else "none")
        print("READING. If only some seeds are broken, use the good seeds for the second run of the study. If every seed except 0 is broken, the vLLM seed key cannot make a second run, "
              "the second run needs another source of randomness. Do not start the runs of seed 1 before this is clear.")
    with open(f"{CHECK_DIR}/seed_check.json", "w") as f:
        json.dump({"seeds": SEEDS, "results": {str(k): v for k, v in results.items()}, "expected_stages": EXPECTED_STAGES}, f, indent=1)
    MON.set_stage(3, "zip")
    import shutil
    zip_path = shutil.make_archive(f"{WORK}/{CHECK_NAME}", "zip", CHECK_DIR)
    print("download", zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB from the Output panel (refresh it first)")
    MON.stop(ok=bool(ok_seeds))
