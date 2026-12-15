# FINAL VALIDATION of a finished run, on 135 games (405 elements, the 15 validation maps played 9 times) with the EXACT weights (QSAMPLER=off), the latest checkpoint of the run.
# The plan asks for a validation every 5 updates on 45 games (that is what the run cell does, TEST_EVERY and VAL_ELEMENTS) and a final one on 135 games after the last update.
# One code cell. Run it after the run cell has ended or has been stopped (stop it, then run the cleanup cell so that the GPUs are free). It starts verl-agent with the settings of
# the run but without training (trainer.val_only), it loads the latest checkpoint of CKPT (trainer.resume_mode=auto) and plays the validation once. It takes about 10 to 15 minutes.
# The line of the result is in FINAL_DIR/stats.csv (tag val, the same columns as the stats.csv of the run) and the zip FINAL_DIR.zip is ready for the Output panel.
import csv
import glob
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "/kaggle/working/grpo")
import re
import preflight
import export_results as ex
import cell_progress
import pandas as pd

FINAL_GAMES = 135
FINAL_ELEMENTS = 3 * FINAL_GAMES
FINAL_ALLOW_PARTIAL = globals().get("FINAL_ALLOW_PARTIAL", False)     # set True before the cell to validate a run that was stopped early
_steps = sorted(int(m.group(1)) for p in glob.glob(CKPT + "/global_step_*") for m in [re.search(r"global_step_(\d+)$", p)] if m)
assert _steps, "FAILED no checkpoint in " + CKPT + ", the run has not saved one yet"
assert FINAL_ALLOW_PARTIAL or _steps[-1] == UPDATES, f"FAILED the latest checkpoint is global_step_{_steps[-1]} but the run has {UPDATES} updates. Let the run finish, or set FINAL_ALLOW_PARTIAL = True to validate the latest one"
FINAL_NAME = f"final_{RUN_NAME}"
WORK = os.path.dirname(os.path.dirname(CKPT))
FINAL_DIR = os.path.join(os.path.dirname(RUN_DIR), FINAL_NAME)
_k = 1
while os.path.exists(f"{FINAL_DIR}/stats.csv"):          # nothing is deleted, a second final validation gets its own folder
    _k += 1
    FINAL_DIR = os.path.join(os.path.dirname(RUN_DIR), f"{FINAL_NAME}_try{_k}")
os.makedirs(FINAL_DIR, exist_ok=True)
YAML = "/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml"
def rows_final(n, split):                                                                      # only the number of rows matters, as in the data cell
    return pd.DataFrame([{"data_source": "text", "prompt": [{"role": "user", "content": ""}], "ability": "agent", "extra_info": {"split": split, "index": i}} for i in range(n)])


rows_final(FINAL_ELEMENTS, "test").to_parquet("/kaggle/working/data/val_final.parquet")
assert len(pd.read_parquet("/kaggle/working/data/val_final.parquet")) == FINAL_ELEMENTS


def key_of(a):
    return a.lstrip("+~").split("=", 1)[0]


REPLACED = {"data.val_batch_size", "data.val_files", "trainer.experiment_name", "trainer.resume_mode", "trainer.save_freq", "trainer.test_freq", "trainer.total_epochs", "trainer.logger",
            "trainer.val_before_train", "trainer.val_only"}
final_args = [a for a in args if key_of(a) not in REPLACED] + [
    f"data.val_batch_size={FINAL_ELEMENTS}", "data.val_files=/kaggle/working/data/val_final.parquet",
    f"trainer.experiment_name={FINAL_NAME}", "trainer.resume_mode=auto",                           # default_local_dir stays CKPT, so the latest checkpoint is loaded
    "trainer.save_freq=-1", "trainer.test_freq=-1", "trainer.total_epochs=1", "trainer.logger=['console']",
    "trainer.val_before_train=True", "trainer.val_only=True",
]
final_args, problems = preflight.check_overrides(final_args, YAML, optional=OPTIONAL_KEYS)
assert not problems, "FAILED the settings do not fit the config of verl-agent. " + " | ".join(problems)
final_env = dict(env, CRAFTAX_SKIP_UPDATES="0", CRAFTAX_STATS_FILE=f"{FINAL_DIR}/stats.csv", CRAFTAX_GAMES_FILE=f"{FINAL_DIR}/games.csv", CRAFTAX_EXPLORE_FILE=f"{FINAL_DIR}/explore_games.csv", CRAFTAX_PROGRESS_FILE=f"{FINAL_DIR}/progress.json", CRAFTAX_EVENTS_FILE=f"{FINAL_DIR}/events.log",
                 TENSORBOARD_DIR=f"{FINAL_DIR}/tb/verl", CRAFTAX_TB_DIR="", STEP_TIMER_DIR=f"{FINAL_DIR}/timing",
                 QSAMPLER="off", QSAMPLER_ARCHIVE_DIR="", QSAMPLER_LOG="", QSAMPLER_LOGRHO_FILE="", QSAMPLER_TIS="0")       # the exact weights, no noise, no archive
cmd = [VPY, "-m", "verl.trainer.main_ppo"] + final_args
print("final validation of", RUN_NAME, "|", FINAL_GAMES, "games |", FINAL_ELEMENTS, "elements | checkpoints", sorted(os.path.basename(p) for p in glob.glob(CKPT + "/global_step_*"))[-3:], "| files in", FINAL_DIR)
if not globals().get("FINAL_DRY_RUN", False):
    ex.cleanup_processes(VENV)
    with open(f"{FINAL_DIR}/run.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd="/tmp/verl-agent", env=final_env, stdout=log, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        MON = cell_progress.Monitor("final validation", FINAL_DIR, ["start verl-agent and load the checkpoint", "validation rollout", "statistics", "zip"], progress_path=f"{FINAL_DIR}/progress.json").start()
        try:
            while proc.poll() is None:
                time.sleep(5)
                MON.set_text(f"{(time.time() - t0) / 60:4.1f} min")
                if time.time() - t0 > 60 * 60:
                    proc.terminate()
                    proc.wait()
                    print("STOPPED after 60 minutes")
                    break
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            print("stopped by hand")
    print("exit code", proc.returncode, "| minutes", round((time.time() - t0) / 60, 1), "| log", f"{FINAL_DIR}/run.log")
    if proc.returncode != 0:
        print(subprocess.run(f"tail -n 40 {FINAL_DIR}/run.log | cut -c1-300", shell=True, capture_output=True, text=True).stdout)
        MON.stop(ok=False)
        raise AssertionError("FAILED the final validation ended with exit code " + str(proc.returncode) + ", the result is not complete")
    ex.cleanup_processes(VENV)
    MON.set_stage(2, "reading stats.csv")
    with open(f"{FINAL_DIR}/stats.csv", encoding="utf-8", newline="") as f:
        vals = [r for r in csv.DictReader(f) if r["tag"] == "val"]
    if not vals:
        MON.stop(ok=False)
    assert vals, "FAILED no validation line in " + FINAL_DIR + "/stats.csv"
    r = vals[-1]
    print(f"FINAL | {RUN_NAME} | games {r['games']} | mean stages {float(r['mean_stages']):.3f} | win rate {float(r['win_rate']):.3f} | team return {float(r['mean_team_return']):.2f} | stage rates",
          [round(float(r[f'stage{k}_rate'] or 0), 2) for k in range(1, 10)])
    MON.set_stage(3, "zip")
    import shutil
    zip_path = shutil.make_archive(f"{WORK}/{FINAL_NAME}", "zip", FINAL_DIR)
    print("download", zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB from the Output panel (refresh it first)")
    MON.stop(ok=True)
