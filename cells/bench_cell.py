# SPEED AND MEMORY OF THE NOISY SAMPLER. One code cell, runs in the commits 13 and 14 only (RUN_BENCH in the settings cell), before the GRPO run, while the GPU is free.
# For the clean model and for the cases of the study (INT3 on the token table, INT2 on attention, INT2 on the MLP) and their Gaussian controls it measures, as mean and standard
# deviation over 10 repeats after 3 warm-up runs
#   generation speed in tokens per second (fp16, a batch of 240 prompts of 300 tokens, 32 new tokens), the extra cost of one weight sync (the quantization in milliseconds),
#   and the peak GPU memory of the generation.
# The files bench_speed.csv, bench_speed.json, bench_speed.md and bench_speed_log.txt go into the run folder, so the export cell puts them into the zip of the run.
# The cell can NEVER stop the commit. If the benchmark fails (no library, out of memory, a timeout) the error is printed and the notebook goes on with the GRPO run.
# The numbers are those of the notebook GPU (a Kaggle T4), the deck says so. The same script runs on a server, see the head of bench_speed.py.
import glob
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, "/kaggle/working/grpo")
import cell_progress

BENCH_DIR = f"/kaggle/working/bench_{RUN_NAME}"
BENCH_CASES = "ao_int3_g32,ao_int3_pc_emb,ao_int2_g32_attn,ao_int2_g32_mlp"      # the cases trained in the commits 13 and 14 (ao_int3_g32, ao_int3_pc_emb) and of the deck table, their gauss_ controls come from --gauss. The clean model is always measured
BENCH_REPEATS, BENCH_WARMUP = 10, 3
BENCH_TIMEOUT_MIN = 25
_ok = False
_mon = None
try:
    os.makedirs(BENCH_DIR, exist_ok=True)
    # VPY is the python of the run (/tmp/venv, torch 2.8, torchao 0.13.0). The system python has another torchao, the first Kaggle try failed there
    cmd = [globals().get("VPY") or sys.executable, "/kaggle/working/grpo/bench_speed.py", "--model", MODEL_DIR, "--out", BENCH_DIR, "--cases", BENCH_CASES, "--gauss",
           "--repeats", str(BENCH_REPEATS), "--warmup", str(BENCH_WARMUP), "--device", "cuda"]
    print(" ".join(cmd))
    _mon = cell_progress.Monitor("speed and memory of the noisy sampler", BENCH_DIR, ["load the model", "time the cases", "write the table"]).start()
    _mon.set_stage(0, "starting bench_speed.py")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = []
    try:
        for line in proc.stdout:
            line = line.rstrip()[:200]
            last = (last + [line])[-15:]
            print(line)
            m = re.search(r"\| (\d+)/(\d+) runs", line)
            if m:
                _mon.set_stage(1, line) if _mon.current != 1 else _mon.set_text(line)
                _mon.set_fraction(int(m.group(1)) / int(m.group(2)), line)
            if time.time() - t0 > BENCH_TIMEOUT_MIN * 60:
                raise TimeoutError(f"the benchmark ran longer than {BENCH_TIMEOUT_MIN} minutes")
        proc.wait()
    except BaseException:
        proc.terminate()                    # the GPU must be free for the GRPO run
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        raise
    assert proc.returncode == 0, f"bench_speed.py ended with code {proc.returncode}, the last lines are above"
    _mon.set_stage(2, "table")
    for _n in ("bench_speed.csv", "bench_speed.json", "bench_speed.md", "bench_speed_log.txt"):
        shutil.copy(f"{BENCH_DIR}/{_n}", f"{RUN_DIR}/{_n}")
    print(open(f"{BENCH_DIR}/bench_speed.md", encoding="utf-8").read())
    print("minutes", round((time.time() - t0) / 60, 1), "| files copied to", RUN_DIR, "(the export cell puts them in the zip)")
    _ok = True
except BaseException as _e:
    if isinstance(_e, KeyboardInterrupt):
        raise                               # the stop button of the user stops the notebook as always
    print("[bench] THE SPEED BENCHMARK FAILED, THE GRPO RUN GOES ON WITHOUT IT:", repr(_e)[:500], flush=True)
finally:
    if _mon is not None:
        _mon.stop(ok=_ok)
    try:
        import torch as _t
        _t.cuda.empty_cache()
    except Exception:
        pass
