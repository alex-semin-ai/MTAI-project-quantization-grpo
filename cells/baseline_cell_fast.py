# STEP 1 OF THE PLAN. THE BASELINE, with the archive for step 3. One code cell, run it after the cell "prepare the command" and before the run cell (MODE must be "real").
# It starts verl-agent with the settings of the run but without training. verl-agent does the validation before training and stops (trainer.val_only). It is the same validation
# as the one every 5 updates, the same 15 validation maps played 3 times (45 games, 135 elements), 150 steps, temperature 1.0, the model is the model of the start (MODEL_DIR),
# the exact weights (QSAMPLER=off). New against the classic cell. The validation also writes the ARCHIVE of every row (about 20,000 rows, prompt tokens, answer tokens and
# the log-probabilities of the sampler) to BASE_DIR/archive, which step 3 (the noise measurement cell) reads, and the report cell part below measures the baseline numbers
# that the plan asks for. success rate, stages, entropy, the share of answers at the 72-token limit, the messages per game.
# A pass takes about 4 to 6 minutes with the fast runner (about 8 with the classic one). Nothing is written into the checkpoints or the run folder of the GRPO run.
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "/kaggle/working/grpo")
import preflight
import export_results as ex
import cell_progress

BASELINE_PASSES = 1        # separate validations of the start model. The first pass uses the seed of the run (vLLM seed 0). Passes 2 and later use another vLLM seed, so their games are new and
                           # the games of all passes are pooled into one line. The archive of the FIRST pass is the one that step 3 reads.
EXPECTED_STAGES = 2.80     # the mean number of stages of the start model with the protocol of the run (artifacts/grpo/baseline_hs32, 45 games). One pass has a standard error of about 0.15.
assert MODE == "real", f"FAILED MODE is {MODE}, the validation of the run has 135 elements only in the real mode, set MODE to real in the settings cell and run the settings cell again"
BASE_NAME = f"baseline_{MODEL_KEY}"
WORK = os.path.dirname(os.path.dirname(CKPT))                        # /kaggle/working
BASE_DIR = os.path.join(os.path.dirname(RUN_DIR), BASE_NAME)
_try = 1
while os.path.exists(BASE_DIR) and os.listdir(BASE_DIR):          # nothing is deleted. A second attempt gets a new folder, so old files cannot mix with the new ones
    _try += 1
    BASE_DIR = os.path.join(os.path.dirname(RUN_DIR), f"{BASE_NAME}_try{_try}")
ARCHIVE_DIR = f"{BASE_DIR}/archive"
YAML = "/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml"
os.makedirs(ARCHIVE_DIR, exist_ok=True)


def key_of(a):
    return a.lstrip("+~").split("=", 1)[0]


REPLACED = {"env.seed", "actor_rollout_ref.rollout.seed", "trainer.experiment_name", "trainer.default_local_dir", "trainer.resume_mode", "trainer.save_freq", "trainer.test_freq", "trainer.total_epochs", "trainer.logger",
            "trainer.val_before_train", "trainer.val_only"}
base_args = [a for a in args if key_of(a) not in REPLACED] + [
    f"trainer.experiment_name={BASE_NAME}", f"trainer.default_local_dir={WORK}/ckpt_{BASE_NAME}", "trainer.resume_mode=disable",      # a new empty folder, the start model is loaded, no checkpoint
    "trainer.save_freq=-1", "trainer.test_freq=-1", "trainer.total_epochs=1", "trainer.logger=['console']",
    "trainer.val_before_train=True", "trainer.val_only=True",                                                                        # validate once, then return before any training
    "env.seed=0",                                                                                                                    # the baseline always uses the seed 0, whatever SEED of the settings is
]
base_args, problems = preflight.check_overrides(base_args, YAML, optional=OPTIONAL_KEYS)
assert not problems, "FAILED the settings do not fit the config of verl-agent. " + " | ".join(problems)
base_env = dict(env, CRAFTAX_SKIP_UPDATES="0", CRAFTAX_STATS_FILE=f"{BASE_DIR}/stats.csv", CRAFTAX_GAMES_FILE=f"{BASE_DIR}/games.csv", CRAFTAX_PROGRESS_FILE=f"{BASE_DIR}/progress.json", CRAFTAX_EVENTS_FILE=f"{BASE_DIR}/events.log",
                TENSORBOARD_DIR=f"{BASE_DIR}/tb/verl", CRAFTAX_TB_DIR="", STEP_TIMER_DIR=f"{BASE_DIR}/timing",
                QSAMPLER="off", QSAMPLER_ARCHIVE_DIR=ARCHIVE_DIR, QSAMPLER_LOG=f"{BASE_DIR}/qsampler.jsonl", QSAMPLER_LOGRHO_FILE="", QSAMPLER_TIS="0")
cmd = [VPY, "-m", "verl.trainer.main_ppo"] + base_args


def command_for(pass_no):
    """The first pass is the validation of the run, the next ones change the seed of vLLM (the key is not in the config file, so it gets a +). Only pass 1 writes the archive."""
    return cmd + ([f"+actor_rollout_ref.rollout.seed={pass_no}"] if pass_no > 1 else [])


MON = cell_progress.Monitor("step 1, baseline of the start model", BASE_DIR, ["start verl-agent", "validation rollout", "statistics and check", "baseline report", "zip"],
                            progress_path=f"{BASE_DIR}/progress.json")
print("validation elements", VAL_ELEMENTS, "| model", MODEL_DIR, "| files in", BASE_DIR, "| archive in", ARCHIVE_DIR)

if not globals().get("BASELINE_DRY_RUN", False):
    MON.start()
    for pass_no in range(1, BASELINE_PASSES + 1):
        ex.cleanup_processes(VENV)                                   # a process of an earlier run would hold the GPUs and the ports
        pass_env = dict(base_env) if pass_no == 1 else dict(base_env, QSAMPLER_ARCHIVE_DIR="")
        with open(f"{BASE_DIR}/run_pass{pass_no}.log", "w") as log:
            proc = subprocess.Popen(command_for(pass_no), cwd="/tmp/verl-agent", env=pass_env, stdout=log, stderr=subprocess.STDOUT, text=True)
            t0 = time.time()
            try:
                while proc.poll() is None:
                    time.sleep(5)
                    MON.set_text(f"pass {pass_no} of {BASELINE_PASSES} | {(time.time() - t0) / 60:4.1f} min")
                    if time.time() - t0 > 45 * 60:
                        proc.terminate()
                        print("STOPPED after 45 minutes")
                        break
            except KeyboardInterrupt:
                proc.terminate()
                print("stopped by hand")
        print("pass", pass_no, "exit code", proc.returncode, "| minutes", round((time.time() - t0) / 60, 1), "| log", f"{BASE_DIR}/run_pass{pass_no}.log")
        if proc.returncode != 0:
            print(subprocess.run(f"tail -n 40 {BASE_DIR}/run_pass{pass_no}.log | cut -c1-300", shell=True, capture_output=True, text=True).stdout)
            MON.stop(ok=False)
            raise AssertionError(f"FAILED pass {pass_no} ended with exit code {proc.returncode}, the tail of the log is above")
    ex.cleanup_processes(VENV)
    MON.set_stage(2, "reading stats.csv")

    # the lines of the passes, and one pooled line when there were several
    path = f"{BASE_DIR}/stats.csv"
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = [r for r in reader if r["tag"] == "val" and int(float(r["update"])) == 0]
    if not rows:
        MON.stop(ok=False)
    assert rows, "FAILED no validation line in " + path + ", look at the logs of the passes"
    for i, r in enumerate(rows, 1):
        print(f"pass {i} | games {r['games']} | mean stages {float(r['mean_stages']):.3f} | team return {float(r['mean_team_return']):.2f} | stage rates",
              [round(float(r[f'stage{k}_rate'] or 0), 2) for k in range(1, 10)])
    first_stages = float(rows[-1]["mean_stages"])                 # the last line is the one of this attempt
    print(f"CHECK the start model of the classic runner had {EXPECTED_STAGES} stages. This pass has {first_stages:.2f}. A difference of more than 0.45 (3 standard errors) means that the fast path "
          f"or the start model is not the same, look at the timing and the log before the GRPO runs.", "OK" if abs(first_stages - EXPECTED_STAGES) <= 0.45 else "DIFFERENT")
    if len(rows) > 1:
        n_all = sum(int(float(r["games"])) for r in rows)
        pooled = {k: "" for k in header}
        pooled.update(tag="val", time=str(round(time.time())), games=str(n_all), update="0")
        for k in header:
            if k in ("tag", "time", "games", "update"):
                continue
            try:
                pooled[k] = str(sum(float(r[k] or 0) * int(float(r["games"])) for r in rows) / n_all)
            except ValueError:
                pooled[k] = ""                                    # a column that is not a number (text) is not pooled
        with open(path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=header, lineterminator="\n").writerow(pooled)
        print(f"POOLED over {len(rows)} passes | games {n_all} | mean stages {float(pooled['mean_stages']):.3f} | team return {float(pooled['mean_team_return']):.2f} | stage rates",
              [round(float(pooled[f'stage{k}_rate']), 2) for k in range(1, 10)])

    # the baseline numbers of the plan, computed from the archive of pass 1 with the start model (entropy needs the model, so this runs on the notebook GPU or CPU)
    archives = sorted(f for f in os.listdir(ARCHIVE_DIR) if f.endswith(".npz")) if os.path.isdir(ARCHIVE_DIR) else []
    if not archives:
        MON.stop(ok=False)
    assert archives, "FAILED no archive in " + ARCHIVE_DIR + ", the validation wrote no rows. Is the patch of the fast runner applied (cell 5) and FASTRL set?"
    ARCHIVE_FILE = f"{ARCHIVE_DIR}/{archives[0]}"
    print("archive", ARCHIVE_FILE, round(os.path.getsize(ARCHIVE_FILE) / 1e6, 1), "MB")
    MON.set_stage(3, "baseline_report.py, the entropy needs the model")
    REPORT_DIR = f"{BASE_DIR}/report"
    rep = subprocess.run([sys.executable, "/kaggle/working/grpo/baseline_report.py", "--archive", ARCHIVE_FILE, "--model", MODEL_DIR, "--stats", f"{BASE_DIR}/stats.csv", "--out", REPORT_DIR,
                          "--response-len", "72"], capture_output=True, text=True)
    print(rep.stdout[-6000:] if rep.returncode == 0 else rep.stdout[-3000:] + rep.stderr[-3000:])
    if rep.returncode != 0:
        MON.stop(ok=False)
    assert rep.returncode == 0, "FAILED baseline_report.py, the lines above say why. The archive and stats are kept, the report can be made again from them"
    MON.set_stage(4, "zip")
    import shutil
    zip_path = shutil.make_archive(f"{WORK}/{BASE_NAME}", "zip", BASE_DIR)
    print("download", zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB from the Output panel (refresh it first). The archive is inside, keep it for step 3.")
    MON.stop(ok=True)
