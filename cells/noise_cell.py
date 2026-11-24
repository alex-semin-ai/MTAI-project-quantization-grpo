# STEP 3 OF THE PLAN. THE NOISE OF THE QUANTIZED SAMPLER WITHOUT TRAINING. One code cell, run it after the baseline cell (step 1), it reads the archive that cell wrote.
# For every config (int8, int4g64, int8e, int4g64e) it measures on every answer token of the archive (about 20,000 rows) how far the quantized sampler is from the exact model.
#   the change of the log-probability of the stored token (log rho, mean, spread, quantiles), KL in both directions over the whole vocabulary, the entropy and its change,
#   the share of tokens with |log rho| above 0.05, the share of tokens whose top choice changed, and the agreement of the top choice on the ACTION tokens (the first line of an answer).
# Two controls for every config. (a) Gaussian noise in the weights of the same strength per tensor (3 seeds). (b) A higher temperature with the same mean entropy.
# The table also shows the pilot of your PTQ homework (the change of the cross-entropy with all layers at 4 bits) next to the new numbers.
# It takes a few minutes on a GPU (the notebook GPU is used, the vLLM run has ended). When it ends, the temperature of the matched control is saved to
# /kaggle/working/noise_<model>/matched_temperature.json, the settings cell reads it for the run mode "temp".
import json
import os
import subprocess
import sys
import time
import glob

sys.path.insert(0, "/kaggle/working/grpo")
import cell_progress

BASE_GLOB = os.path.join(os.path.dirname(RUN_DIR), f"baseline_{MODEL_KEY}*", "archive", "*.npz")
if not globals().get("ARCHIVE_FILE"):
    # the newest archive of this session (a second attempt of step 1 has its own folder), else one that came back through the Input panel (a new session, the zip of step 1 added as a dataset)
    found = sorted(glob.glob(BASE_GLOB), key=os.path.getmtime) or sorted(glob.glob("/kaggle/input/**/val_archive_*.npz", recursive=True), key=os.path.getmtime)
    ARCHIVE_FILE = found[-1] if found else None
assert ARCHIVE_FILE and os.path.exists(ARCHIVE_FILE), "FAILED no archive, run the baseline cell (step 1) first. Looked for " + BASE_GLOB + " and in /kaggle/input"
NOISE_DIR = f"/kaggle/working/noise_{MODEL_KEY}"
NOISE_CONFIGS = "int8,int4g64,int8e,int4g64e"
NOISE_MAX_ROWS = 0                      # 0 means every row of the archive. Put 2000 here for a quick look
MATCH_CONFIG = "int4g64"                # the config whose entropy the temperature control must match, it is the one of the run modes "q4" and "temp"
import torch as _torch
DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"
cmd = [sys.executable, "/kaggle/working/grpo/measure_noise.py", "--model", MODEL_DIR, "--archive", ARCHIVE_FILE, "--out", NOISE_DIR, "--configs", NOISE_CONFIGS, "--device", DEVICE,
       "--seeds", "3", "--pilot-dir", "/kaggle/working/grpo/pilot"] + (["--max-rows", str(NOISE_MAX_ROWS)] if NOISE_MAX_ROWS else [])
print(" ".join(cmd))
t0 = time.time()
N_CONFIGS = len(NOISE_CONFIGS.split(","))
MON = cell_progress.Monitor("step 3, noise of the quantized sampler", NOISE_DIR, ["load archive and clean pass", "configs, quantize and measure", "temperature search", "table, figure, save"]).start()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
done_cfg = 0
try:
  for line in proc.stdout:                 # the tool prints one line per stage with the time and an estimate of the rest
      line = line.rstrip()[:200]
      text = cell_progress.strip_time_prefix(line)
      print(line)
      if text.startswith("stage 1"):
          MON.set_stage(0, line)
      elif text.startswith("stage 2"):
          MON.set_stage(1, line) if MON.current != 1 else MON.set_text(line)
      elif text.startswith("stage 3"):
          done_cfg += 1
          MON.set_fraction(done_cfg / N_CONFIGS, line)
      elif text.startswith("stage 4"):
          MON.set_stage(2, line)
  proc.wait()
except BaseException:                    # stop pressed or any error. The measurement must not stay on the GPU
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    MON.stop(ok=False)
    raise
MON.set_stage(3, "table and figure")
print("exit code", proc.returncode, "| minutes", round((time.time() - t0) / 60, 1))
if proc.returncode != 0:
    MON.stop(ok=False)
assert proc.returncode == 0, "FAILED the noise measurement, the lines above say why"
summary = json.load(open(f"{NOISE_DIR}/noise_summary.json"))
temps = {r["config"]: r["T"] for r in summary["rows"] if r.get("variant") == "temp" and r.get("T") is not None}
print("temperature with the same mean entropy as the quantized sampler", {k: round(float(v), 3) for k, v in temps.items()})
notes = {r["config"]: r.get("temp_note") for r in summary["rows"] if r.get("variant") == "temp" and r.get("temp_note")}
if notes:
    print("NOTE about the temperature search", notes)
json.dump({"model": MODEL_KEY, "notes": notes, "match_config": MATCH_CONFIG, "T": float(temps[MATCH_CONFIG]) if MATCH_CONFIG in temps else None, "all": {k: float(v) for k, v in temps.items()}},
          open(f"{NOISE_DIR}/matched_temperature.json", "w"))
print(open(f"{NOISE_DIR}/noise_table.md").read()[:7000])
import shutil
zip_path = shutil.make_archive(f"/kaggle/working/noise_{MODEL_KEY}", "zip", NOISE_DIR)
print("download", zip_path, round(os.path.getsize(zip_path) / 1e6, 1), "MB. The figure logrho_hist.png is in the folder", NOISE_DIR)
MON.stop(ok=True)
print("Keep the zip. In a new session add it as a dataset, the cells find matched_temperature.json and the archive in /kaggle/input.")
try:
    from IPython.display import Image, display
    display(Image(f"{NOISE_DIR}/logrho_hist.png"))
except Exception as e:
    print("figure not shown", repr(e)[:100])
