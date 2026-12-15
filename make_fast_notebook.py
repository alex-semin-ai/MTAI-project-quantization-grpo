"""Builds kaggle_grpo_fast_quant.ipynb, the notebook of the FAST runner with the quantized sampler, from the notebook of the classic runner (experiment_results/grpo/kaggle_grpo_verl_agent.ipynb).
The classic notebook is read and never changed. Every change is an exact text replacement with a check that the text was found exactly once, so a changed classic notebook stops the build
instead of giving a wrong notebook. Run  python make_fast_notebook.py   (no arguments, it writes next to this file).

What changes against the classic notebook
  cell 0   the explanation (new)
  cell 4   writes the new modules too (qsampler_hook, quant_sampler, archive_io, ptq_lib, patch_verl_agent_fast, measure_noise, baseline_report and the pilot tables of the PTQ homework)
  cell 5   applies patch_verl_agent_fast.py (the 20 classic patches first, then the fast ones) instead of patch_verl_agent.py
  cell 6   the settings get the experiment block (QMODE, SEED, UPDATES, TIS, CUDA_GRAPHS), the group 10 and the micro batches of the fast runner, and the derived settings at the end
  cell 8   is split in two. "prepare the command" (everything up to the command, it starts nothing) and "the run" (starts verl-agent). Between them the cells of step 1 (baseline with
           archive) and step 3 (noise measurement) can run, they need the prepared command.
  new      step 1 cell, step 3 cell and the final validation cell, from cells/*.py
"""
import ast
import copy
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manager_games import patch_manager_text  # noqa: E402
from explore_manager import patch_manager_text as patch_explore_text  # noqa: E402
from explore_host import patch_host_text as patch_explore_host  # noqa: E402
import quant_sampler as _qs  # noqa: E402            (only to read the names of the library cases)
LIB_NAMES = tuple(sorted(n for n, c in _qs.NAMED.items() if c.backend != "own"))
import json as _json  # noqa: E402
_STUDY_FILE = Path(__file__).resolve().parent / "lib_study.json"
LIB_STUDY = _json.loads(_STUDY_FILE.read_text(encoding="utf-8")) if _STUDY_FILE.exists() else {"matched_T": {}, "schedules": {}, "plan2": {}, "source": "none"}      # made by make_lib_study.py from a sweep
assert all(k in LIB_STUDY for k in ("matched_T", "schedules", "plan2")), "FAILED lib_study.json needs the keys matched_T, schedules and plan2"
assert all(int(k) >= 11 for k in LIB_STUDY["plan2"]), "FAILED the commits of plan2 are numbered 11 and up, a number 1 to 4 would replace the first plan"      # cases that call torchao, Model Optimizer or plain torch functions, and their gauss controls

HERE = Path(__file__).resolve().parent
CLASSIC = HERE.parent / "grpo" / "kaggle_grpo_verl_agent.ipynb"
OUT = HERE / "kaggle_grpo_fast_quant.ipynb"
OUT_CHECK = HERE / "kaggle_seed_check.ipynb"

MODULES = ["qsampler_hook.py", "quant_sampler.py", "archive_io.py", "ptq_lib.py", "patch_verl_agent_fast.py", "measure_noise.py", "baseline_report.py", "cell_progress.py", "run_list.py", "lib_backends.py", "bench_speed.py"]
PILOT = ["pilot/5m_sensitivity_W4.csv", "pilot/5m_sensitivity_W8A8.csv", "pilot/5m_mixed.csv", "pilot/5m_hparam.csv", "pilot/5m_baseline.csv"]


def sub(src, old, new, count=1, what=""):
    n = src.count(old)
    assert n == count, f"FAILED the text to replace was found {n} times, expected {count}. {what} {old[:100]!r}"
    return src.replace(old, new)


def sub_line(src, prefix, new_line, what=""):
    """Replaces the one line that starts with prefix."""
    lines = src.split("\n")
    idx = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(idx) == 1, f"FAILED expected one line starting with {prefix!r}, found {len(idx)}. {what}"
    lines[idx[0]] = new_line
    return "\n".join(lines)


def lines_of(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def code(text):
    return {"cell_type": "code", "metadata": {}, "source": lines_of(text), "outputs": [], "execution_count": None}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines_of(text)}


def text_of(cell):
    return "".join(cell["source"])


INTRO = """# GRPO with verl-agent on Craftax-Coop, FAST runner with a quantized sampler (two T4 GPUs)

This is the fast version of `kaggle_grpo_verl_agent.ipynb`. The classic notebook is untouched, use it when you want the classic behavior. This notebook has two additions.

**1. The quantized sampler.** The learner always keeps the exact weights. The games are played by the copy of the weights that vLLM holds, and verl-agent makes this copy at every update.
With `QMODE` the copy gets a noise on its way into vLLM. `control` no noise, `q8` INT8 per channel, `q4` INT4 in groups of 64, `q8e` and `q4e` the same with the token table (86 percent of the weights),
`gauss` Gaussian noise in the weights with the same strength as the INT4 quantization, `temp` no weight noise and a higher sampling temperature with the same mean entropy as `q4`.
The noise is applied by `qsampler_hook.py` (patched into verl-agent by `patch_verl_agent_fast.py`), the quantizer is `quant_sampler.py`, built on `ptq_lib.py` of your PTQ homework.

**2. The speed.** The classic runner copied the weights into vLLM, woke it and put it to sleep before every one of the 150 game steps (0.44 s of sleep and 0.08 s of wake up per step in your run),
tokenized every row twice (0.72 s per step) and ran the 50257 x 96 output head on all 1000 positions of a row. The fast runner copies the weights once per update, lets vLLM sleep once per rollout,
tokenizes in one batch, applies the head to the answer positions only, and can use CUDA graphs in vLLM. The tests show that it gives the same numbers as the classic code
(`tests/test_hook.py`, `tests/test_patch_fast.py`). The speed itself is not measured yet, compare the table of the step timing of a stress run with your classic one.

## Run order
1. Cells 1 to 7, as in the classic notebook (model, files, environment, settings, data). The data cell writes the small parquet files that the later cells need.
2. Run the notebook once with `MODE = "smoke"` and once with `MODE = "stress"` in the settings cell, as before. If vLLM fails with a CUDA graph or compile error, set `CUDA_GRAPHS = False`.
3. Set `MODE = "real"` and run the settings cell again. Run **Prepare the command**.
4. **Step 1**, the baseline cell. It validates the start model (45 games), writes the archive of all rows (about 20,000) and prints the baseline numbers. It must give about 2.80 stages.
5. **Step 3**, the noise cell. It measures the noise of the quantized samplers on the archive, without training, and the two controls.
6. **Step 4 and 5**, the run cell. Set `QMODE` and `SEED` in the settings cell before. The 10 runs of the plan are `control`, `q8`, `q4`, `gauss`, `temp`, each with `SEED` 0 and 1. A run has 20 updates and a validation every 5. SEED 0 plays the training maps in the same order as your original GRPO run (`env.seed=0`), and all runs play the same 15 validation maps. With `SEED_KIND = "order"` (default) `SEED` 1 changes `env.seed`, which only shuffles the order of the same training maps, and the noise seed. The older way, a vLLM seed, started from a broken policy and is kept as `SEED_KIND = "vllm"` only to reproduce that. QMODE can also be a library case, a `temp_<case>` control or a noise schedule, see README_FAST.md.
The value of `TIS` must be the same in all 10 runs (it is `True` in the settings cell).
**Save and Run All.** The switches `RUN_STEP1`, `RUN_STEP3` and `RUN_FINAL` in the settings cell let the commit of Kaggle run the notebook from top to bottom. One commit runs one setting (`COMMIT = 0`, with `QMODE` and `SEED`) or a list of 2 or 3 settings (`COMMIT = 1` to `4`, the 10 runs of the plan in 4 commits, the last cell of the notebook makes the runs after the first one). Smoke and stress are commits with `MODE` set to that value, they skip steps 1 and 3 and the final validation by themselves. The first real commit runs step 1 and step 3, the next ones set both switches to `False`.
7. After a run, stop it, run the cleanup cell, then the **final validation** cell at the end (135 games with the exact weights).
"""


SEED_INTRO = """# Seed check of the start model (two T4 GPUs)

The GRPO runs of seed 1 started from a policy that behaved very differently at update 0 than the runs of seed 0, with the same start weights. This notebook finds out why that can happen.
It validates the START model once for each vLLM seed (0 to 7), 45 games per seed, nothing is trained, and prints the mean stages, the team return, the answer length, the share of short answers,
the share of the most common answer and the mean log-probability of the sampled tokens for every seed. It takes about one hour.

It uses the same setup cells as the GRPO notebook (cells 1 to 7 and the prepare cell). Use **Save and Run All**. The inputs are the same as for the GRPO notebook (the game bundle with the start model).
The result is the table at the end of the last cell and the zip `seedcheck_<model>.zip` in the Output panel.
"""

DRIVER_HEAD = '''# PACK THE OUTPUT AND RUN THE OTHER RUNS OF THE COMMIT (run list). Kaggle lets you download only all files or one file at a time, so this cell makes few big files.
#   results_<tag>.zip          logs, statistics, games.csv, qsampler.jsonl, histograms, TensorBoard files and final validations of every run, restore_models.py, commit_info.json
#   models_<tag>_partNN.zip    the raw checkpoints (FSDP shards with the optimizer state), byte for byte, in parts of at most PACK_MAX_MB megabytes
#   models_<tag>_manifest.json the parts and files with sha256, restore_models.py puts the files back and checks them (python restore_models.py PARTS_FOLDER OUT_FOLDER)
# It packs after the first run and after every other run (the files are replaced by a fuller version), so a commit that is stopped by the 12 hour limit still has the archives of the finished runs.
# It does nothing else, never raises, and deletes only the parts that an earlier pack of the same tag wrote.
import sys
sys.path.insert(0, "/kaggle/working/grpo")
PACK_MAX_MB = 450             # every model part is at most this big (Kaggle downloads one file at a time, stay below 500)
'''

DRIVER_TAIL = '''

def pack_now():
    tag = f"commit{COMMIT}" if COMMIT else RUN_NAME
    info = {"COMMIT": COMMIT, "RUNS": RUNS, "MODE": MODE, "QMODE_of_the_last_run": QMODE, "SEED_of_the_last_run": SEED, "SEED_KIND": globals().get("SEED_KIND"), "TIS": globals().get("TIS"),
            "MATCHED_T": globals().get("MATCHED_T"), "SCHEDULES": globals().get("SCHEDULES"), "UPDATES": globals().get("UPDATES"), "RUN_NAME_of_the_last_run": RUN_NAME, "packed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch as _t
        info["torch"] = _t.__version__
    except Exception:
        pass
    try:
        import torchao as _ta
        info["torchao"] = _ta.__version__
    except Exception:
        pass
    return pack_all("/kaggle/working", tag, info, RESTORE_SCRIPT, limit_mb=PACK_MAX_MB)


import time
try:
    pack_now()
except Exception as _pe:
    print("[pack] FAILED", repr(_pe)[:300])
if RUNS and len(RUNS) > 1:
    import run_list
    run_list.drive(globals(), RUNS, get_ipython().user_ns.get("In", []), SESSION_HOURS, MIN_HOURS_LEFT, after_run=pack_now)
else:
    print("run list: one run in this commit, nothing to do here")
'''


def driver_cell(here):
    """The text of the last cell. The source of pack_outputs.py and the text of restore_models.py are put into it, so the notebook needs no extra file."""
    pack_src = (here / "pack_outputs.py").read_text(encoding="utf-8")
    restore_src = (here / "restore_models.py").read_text(encoding="utf-8")
    return DRIVER_HEAD + "\n" + pack_src + "\nRESTORE_SCRIPT = " + repr(restore_src) + "\n" + DRIVER_TAIL


EXPORT_EXTRA = '''# The fast runner writes three files that the classic export does not take. games.csv (every game of training and validation), qsampler.jsonl (one line per weight copy) and
# logrho_hist.jsonl (the log-ratio histograms). They go into the same zip, in the folder of the run, so analyze_study.py finds them. Nothing in the run folder is changed.
import zipfile as _zf
_added = []
with _zf.ZipFile(report["zip"], "a", _zf.ZIP_DEFLATED) as _z:
    for _n in ("games.csv", "explore_games.csv", "qsampler.jsonl", "logrho_hist.jsonl", "bench_speed.csv", "bench_speed.json", "bench_speed.md", "bench_speed_log.txt"):
        _p = f"{RUN_DIR}/{_n}"
        if os.path.exists(_p):
            _z.write(_p, arcname=f"{RUN_NAME}/{_n}")
            _added.append(_n)
print("added to the zip", report["zip"], _added)
'''


def switched(text, flag, what):
    """Wraps the body of a cell in  if globals().get(flag, True):  so that a switch of the settings cell can skip the cell (Kaggle Save and Run All runs every cell in order).
    The comment lines at the top of the cell stay where they are, the first of them is what the tests and the reader use to find the cell."""
    lines = text.split("\n")
    k = 0
    while k < len(lines) and (lines[k].startswith("#") or not lines[k].strip()):
        k += 1
    body = ["    " + ln if ln.strip() else ln for ln in lines[k:]]
    return "\n".join(lines[:k] + [f"if globals().get({flag!r}, True):"] + body + ["else:", f"    print({what!r})"])


def guarded_first_run(text):
    """Wraps the body of the final validation cell in try/except. The first run of a commit is made by the plain cells of the notebook, and a failed run makes this cell raise
    (no checkpoint, or the last checkpoint is not the last update). Save and Run All stops at the first failing cell, so the run list cell at the end would never start the other
    runs of the commit (review of 2026-12-06). In the first run of a commit with several runs the error is printed and the notebook goes on. In the runs 2 and later (_NEXT_RUN is set
    by run_list.py) and in a commit with one run the error is raised as before."""
    lines = text.split("\n")
    k = 0
    while k < len(lines) and (lines[k].startswith("#") or not lines[k].strip()):
        k += 1
    body = ["    " + ln if ln.strip() else ln for ln in lines[k:]]
    tail = ["except Exception as _fv_err:",
            "    if \"_NEXT_RUN\" in globals() or not (globals().get(\"RUNS\") and len(RUNS) > 1):",
            "        raise",
            "    print(\"[final validation] THE FIRST RUN OF THIS COMMIT FAILED HERE, the final validation of it is skipped:\", repr(_fv_err)[:400], flush=True)",
            "    print(\"[final validation] the run list below goes on with the other runs of the commit\", flush=True)"]
    return "\n".join(lines[:k] + ["try:"] + body + tail)


def patch_files_entry(c4, key, fn):
    """cell 4 of the classic notebook is code with a dictionary FILES of file texts. Returns the code with the text of one file changed by fn (the literal is read, changed and written again)."""
    tree = ast.parse(c4)
    lines = c4.split("\n")
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln.encode("utf-8")) + 1)
    raw = c4.encode("utf-8")
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == key:
                    a = offs[v.lineno - 1] + v.col_offset
                    b = offs[v.end_lineno - 1] + v.end_col_offset
                    new_text = fn(ast.literal_eval(v))
                    return (raw[:a] + repr(new_text).encode("utf-8") + raw[b:]).decode("utf-8")
    raise AssertionError("FAILED the key " + key + " is not in the FILES dictionary of cell 4")


def build():
    nb = json.loads(CLASSIC.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) == 14, len(cells)

    # ---------------------------------------------------------------- cell 1, the start time of the session (the run list keeps within the 12 hours of a commit)
    c1 = text_of(cells[1])
    assert c1.startswith("import os, sys, glob"), "FAILED cell 1 does not start as expected"
    cells[1]["source"] = lines_of("import time as _time\nCOMMIT_T0 = _time.time()      # start of the session, the run list of the settings cell uses it to stay within the 12 hours of a Kaggle commit\n" + c1)

    # ---------------------------------------------------------------- cell 4, the modules
    c3 = sub(text_of(cells[3]), 'cands = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model.safetensors", recursive=True)]',
             'TRAINED = ("/fast_", "/final_", "/baseline_", "/ckpt", "/export", "/runs/", "model_run", "global_step")      # outputs of earlier runs have a model.safetensors too, they are not the start model\n'
             'cands = sorted(d for d in (os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model.safetensors", recursive=True)) if not any(x in d.replace(chr(92), "/") for x in TRAINED))', what="cell 3")
    cells[3]["source"] = lines_of(c3)

    c4 = patch_files_entry(text_of(cells[4]), "craftax_verl/manager.py", lambda t: patch_explore_text(patch_manager_text(t)))      # games.csv and explore_games.csv, one line per game
    c4 = patch_files_entry(c4, "craftax_verl/host.py", patch_explore_host)      # position and inventory of the agents for the state measures
    tail = "\n}\nfor rel, text in FILES.items():\n    open('/kaggle/working/grpo/' + rel, 'w', encoding='utf-8', newline='').write(text)\nprint('written', ', '.join(FILES))"
    assert c4.endswith(tail), "FAILED the end of cell 4 is not what the build expects"
    body = c4[: -len(tail)]
    assert body.endswith(","), "FAILED the FILES dict does not end with a comma"
    add = ""
    for rel in MODULES + PILOT:
        add += f"\n    {rel!r}: {(HERE / rel).read_text(encoding='utf-8')!r},"
    new_tail = ("\n}\nfor rel, text in FILES.items():\n    os.makedirs(os.path.dirname('/kaggle/working/grpo/' + rel), exist_ok=True)\n"
                "    open('/kaggle/working/grpo/' + rel, 'w', encoding='utf-8', newline='').write(text)\nprint('written', ', '.join(FILES))")
    cells[4]["source"] = lines_of(body + add + new_tail)

    # ---------------------------------------------------------------- cell 5, the patches
    c5 = sub(text_of(cells[5]), 'sh(f"{VPY} /kaggle/working/grpo/patch_verl_agent.py /tmp/verl-agent")',
             'sh(f"{VPY} /kaggle/working/grpo/patch_verl_agent_fast.py /tmp/verl-agent")      # the 20 classic patches first (patch_verl_agent.py, same folder), then the fast and quantized-sampler patches',
             what="cell 5")
    c5 = sub(c5, 'VPY = VENV + "/bin/python"\n',
             'VPY = VENV + "/bin/python"\n'
             '# torchao for the library cases (QMODE ao_...). Pinned to the release for torch 2.8 (the torch of vLLM 0.11.0) and installed WITHOUT dependencies, so no package of the environment changes.\n'
             '# If it fails the other modes still work, and a library case stops in the pre-flight of the settings cell with the reason.\n'
             'sh(f"uv pip install --python {VPY} --no-deps torchao==0.13.0", check=False)\n', what="cell 5 torchao")
    cells[5]["source"] = lines_of(c5)

    # ---------------------------------------------------------------- cell 6, the settings
    c6 = text_of(cells[6])
    c6 = sub_line(c6, "GROUP = 5 ", "GROUP = 10                    # games per map. The server run of the 5M model used 10 (your supervisor: 10 or more for the 5M models, 5 for the 124M models)", "cell 6")
    experiment = '''
# ---------------------------------------------------------------------------------------------------------------------------------------------------- THE EXPERIMENT (fast runner)
# QMODE chooses the sampler of the run. The learner keeps the exact weights, the games are played by the copy that vLLM holds, made at every update (see the first cell).
#   "control"  the exact copy, no noise                          "q8"   INT8 per channel                              "q4"   INT4 in groups of 64
#   "q8e","q4e" the same, and the token table is quantized too   "gauss" Gaussian noise of the same strength as q4    "temp" higher temperature, same mean entropy as q4 (from the noise cell)
#   "q4m"      INT4 in groups of 64 with the 6 most sensitive tensors of your PTQ homework kept at INT8
#   library cases (33, see quant_sampler.LIB_CASES) such as "ao_int3_g64e", their "gauss_<case>" controls, "temp_<case>" (the clean model at the temperature with the same entropy, T from the sweep) and "sched_a", "sched_b" (noise schedules)
QMODE = "control"
SEED_KIND = "order"           # what SEED changes. "order" (default) = env.seed, the ORDER of the training maps (the same maps, the validation maps never change), and the seed of the sampler noise. "vllm" = the seed of vLLM, the three runs of seed 1 made with it started from a broken policy (0.07 stages at update 0 against 2.6), do not use it. SEED 0 is the original run in both kinds
SEED = 0                      # 0 and 1 are the two seeds of the plan. It changes the seed of the sampler noise and, with SEED_KIND order, the order of the training maps (env.seed). SEED 0 plays the maps of the original GRPO run in its order
UPDATES = 20                  # updates of a run (the plan). A run that stops goes on from its last checkpoint
TIS = True                    # the same value in all 10 runs (the plan uses True). True turns on the truncated importance sampling, the correction for the difference between the sampler and the learner
TIS_C = 2.0                   # the weight of a token is min(p_learner / p_sampler, TIS_C)
CUDA_GRAPHS = True            # vLLM with CUDA graphs, faster decoding. If the smoke test fails with a CUDA graph or compile error set False (not tested on a T4)
TEMP_T = None                 # the temperature of the mode "temp". None reads it from the noise cell (matched_temperature.json), or put a number here
LEARNER_T = "exact"            # for the mode temp. "exact" trains the exact policy (temperature 1) while vLLM samples at TEMP_T, "tempered" is the classic behavior (the learner divides by TEMP_T too)
# Kaggle "Save and Run All" runs every cell in order. These switches decide which of the long cells take part. Step 1 and step 3 are needed once (their results are kept), the
# 10 runs then use RUN_STEP1 = False and RUN_STEP3 = False. The defaults run everything in the real mode and nothing of it in the smoke and stress modes.
RUN_STEP1 = MODE == "real"    # the baseline cell (step 1), 5 to 10 minutes
RUN_STEP3 = MODE == "real"    # the noise cell (step 3), needs the archive of step 1 in this session or as an input dataset
RUN_FINAL = MODE == "real"    # the final validation cell (135 games), needs a finished run of UPDATES updates
VALIDATE_CLEAN = True         # True validates with the exact weights (it measures the policy), False validates the noisy copy too
# The 10 runs of the plan in 4 commits (Save and Run All). COMMIT chooses the list of the commit, the notebook runs its settings one after another in this session.
# COMMIT 0 is one run with QMODE and SEED above (smoke, stress, or a single run). Commit 1 also runs step 1 and step 3, the commits 2 to 4 skip them and need the dataset with
# matched_temperature.json (the output of commit 1) as an input for the mode temp.
PLAN = {1: [("control", 0), ("q8", 0), ("q4", 0)], 2: [("gauss", 0), ("temp", 0)], 3: [("control", 1), ("q8", 1), ("q4", 1)], 4: [("gauss", 1), ("temp", 1)]}
# The second study (library cases chosen from a sweep without training, see run_lib_sweep.py and select_cases.py). Commits 11 and up, filled from lib_study.json when the notebook is built.
PLAN2 = @@PLAN2@@
PLAN.update(PLAN2)
COMMIT = 0
SESSION_HOURS = 12.0          # the limit of a Kaggle commit
MIN_HOURS_LEFT = 3.5          # a new run of the list starts only when at least this many hours are left (a run takes about 2.5 hours of training, measured in the commits 1 and 2, about 2.9 hours with start-up, export and final validation, plus the export and the final validation)
assert COMMIT == 0 or COMMIT in PLAN, f"FAILED COMMIT must be 0 or one of {sorted(PLAN)}, got {COMMIT}"
RUNS = PLAN.get(COMMIT, [])
if RUNS:
    QMODE, SEED = RUNS[0]                 # the first run of the list is made by the cells of the notebook, the other runs by the last cell
    if COMMIT > 1:
        RUN_STEP1 = RUN_STEP3 = False
if "_NEXT_RUN" in globals():              # set by run_list.drive() for the runs 2 and later of the list
    QMODE, SEED = _NEXT_RUN
    RUN_STEP1 = RUN_STEP3 = False
RUN_BENCH = MODE == "real" and COMMIT in (13, 14) and "_NEXT_RUN" not in globals()      # the speed and memory benchmark cell (bench_speed.py), commits 13 and 14 only, a few minutes before the first run of the commit
'''
    c6 = sub(c6, "KL_COEF = 0.01\n", "KL_COEF = 0.01\n" + experiment.replace("@@PLAN2@@", repr({int(k): [tuple(x) for x in v] for k, v in LIB_STUDY["plan2"].items()})), what="cell 6")
    c6 = sub_line(c6, "TOTAL_UPDATES = ", 'TOTAL_UPDATES = 2 if MODE in ("smoke", "stress") else UPDATES     # the plan, 20 updates per run. The run goes on from its last checkpoint', "cell 6")
    c6 = sub_line(c6, "RUN_NAME = ", 'RUN_NAME = f"{MODE}_{QMODE}_{MODEL_KEY}" if MODE != "real" else f"fast_{QMODE}_s{SEED}_{MODEL_KEY}_g{GROUP}_lr{LR:.0e}"      # the learning rate, the mode and the seed are in the name: a checkpoint keeps the learning rate of its optimizer, so a run with other settings must not resume it', "cell 6")
    c6 = sub_line(c6, "MICRO_BATCH = 16", "MICRO_BATCH = 64               # rows per forward and backward pass on one GPU of the learning step. The output head works on the answer positions only now, so the logits are small and 64 should fit (the classic runner needed 16, 6.9 GB). The stress run prints the memory, lower it if it does not fit", "cell 6")
    c6 = sub_line(c6, "LOGPROB_MICRO_BATCH = 32", "LOGPROB_MICRO_BATCH = 64       # rows per pass of the two passes without gradient (old and reference log-probabilities)", "cell 6")
    # number of GPUs and the vLLM share, for a server. The defaults are the Kaggle values (2 T4 and 0.4), so a Kaggle run does not change. On a server set the environment variables N_GPUS and GPU_MEM_UTIL before the notebook starts
    # (for one V100 of 32 GB: N_GPUS=1, GPU_MEM_UTIL=0.2, and CUDA_VISIBLE_DEVICES=<the free card>). MINI_BATCH is a count over all GPUs, so the number of optimizer steps per update stays the same.
    c6 = sub_line(c6, "GPU_MEM_UTIL = 0.4", 'N_GPUS = int(__import__("os").environ.get("N_GPUS", "2"))                      # GPUs of the machine that the run uses, 2 on Kaggle. Set the environment variable N_GPUS for a server (1 for one card)\n'
                  'GPU_MEM_UTIL = float(__import__("os").environ.get("GPU_MEM_UTIL", "0.4"))   # share of the TOTAL memory of a GPU that vLLM keeps (weights and cache). 0.4 of a 15 GB T4 is 6 GB, the same 6 GB on a 32 GB V100 is about 0.2. The stress run prints the memory, check it there\n'
                  'assert N_GPUS >= 1 and 0.05 <= GPU_MEM_UTIL <= 0.9, f"FAILED N_GPUS {N_GPUS} or GPU_MEM_UTIL {GPU_MEM_UTIL} is out of range"', "cell 6")
    derived = '''
# ---------------------------------------------------------------------------------------------------------------------------------------------------- derived settings of the experiment
QMAP = {"control": "off", "q8": "int8", "q4": "int4g64", "q8e": "int8e", "q4e": "int4g64e", "q4m": "int4g64m", "gauss": "gauss_int4g64", "temp": "temp"}
LIB_NAMES = @@LIB_NAMES@@      # QMODE can also be the name of a case that calls a library (ao_ = torchao, mo_ = Model Optimizer, tn_ = plain torch) or its gauss_ control, see quant_sampler.NAMED
QMAP.update({n: n for n in LIB_NAMES})
MATCHED_T = @@MATCHED_T@@      # the temperature with the same mean entropy as a library case, from the sweep (measure_noise.py, stage 4)
QMAP.update({"temp_" + c: "temp" for c in MATCHED_T})      # QMODE temp_<case> is the clean model at that temperature
SCHEDULES = @@SCHEDULES@@      # QMODE sched_... = a noise schedule, "sched:caseA@0,caseB@8,off@14" (policy versions, the number of finished updates)
QMAP.update(SCHEDULES)
assert QMODE in QMAP, f"FAILED QMODE must be one of {sorted(QMAP)}, got {QMODE}"
_PRE = [QMODE] if QMODE in LIB_NAMES else []
if QMAP[QMODE].startswith("sched:"):
    _PRE = [c for c in re.findall(r"([a-z0-9_]+)@", QMAP[QMODE]) if c in LIB_NAMES]
for _case in _PRE:                      # pre-flight. Each library case runs on a small matrix in the python of verl-agent, so a library that is missing or has another API stops here and not after hours of training
    PREFLIGHT = ("import sys; sys.path.insert(0, '/kaggle/working/grpo')\\n"
                 "import torch, quant_sampler as qs, lib_backends as lb\\n"
                 "c = qs.get_config('" + _case + "'); torch.manual_seed(0)\\n"
                 "n = {'emb': 'transformer.wte.weight', 'mlp': 'transformer.h.0.mlp.c_fc.weight'}.get(c.scope, 'transformer.h.0.attn.c_attn.weight')\\n"
                 "w = (torch.randn(300, 96) if c.scope == 'emb' else torch.randn(96, 384)) * 0.05\\n"
                 "q = qs.quantize_weight(w, n, c, qs.make_generator(0, n) if c.kind == 'gauss' else None)\\n"
                 "assert torch.isfinite(q).all() and not torch.equal(q, w)\\n"
                 "print(lb.backend_versions(), 'rms error', round(float((q - w).pow(2).mean().sqrt()), 5))\\n")
    _pf = subprocess.run([VPY, "-c", PREFLIGHT], capture_output=True, text=True)
    assert _pf.returncode == 0, f"FAILED the library case {_case} does not run in the python of verl-agent. The last lines of its error " + (_pf.stderr or _pf.stdout)[-700:]
    print("library case", _case, "works in the python of verl-agent |", _pf.stdout.strip())
SAMPLER_TEMPERATURE = 1.0
IS_TEMP = QMAP[QMODE] == "temp"
if IS_TEMP and LEARNER_T == "exact" and not TIS:
    print("WARNING the mode temp with LEARNER_T exact is biased without TIS. Use TIS = True in all 10 runs, the same value everywhere")
if IS_TEMP:
    t = TEMP_T
    if t is None and QMODE.startswith("temp_"):
        t = MATCHED_T.get(QMODE[5:])
        assert t is not None, f"FAILED no matched temperature for {QMODE}, set TEMP_T by hand"
    if t is None:
        import glob
        tf = f"/kaggle/working/noise_{MODEL_KEY}/matched_temperature.json"
        if not os.path.exists(tf):                  # a new session: the file comes back from the Input panel when the zip of the noise cell was added as a dataset
            found = sorted(glob.glob("/kaggle/input/**/matched_temperature.json", recursive=True))
            tf = found[0] if found else tf
        assert os.path.exists(tf), "FAILED the mode temp needs the temperature of the noise cell (step 3, file " + tf + ") or TEMP_T set by hand"
        tj = json.load(open(tf))
        t = tj["T"]
        assert tj.get("model", MODEL_KEY) == MODEL_KEY, "FAILED the matched temperature was measured for the model " + str(tj.get("model")) + ", not " + MODEL_KEY
        assert t is None or 0.5 < float(t) < 4.0, f"FAILED the matched temperature {t} is at the end of the search range (see the notes of the noise cell), set TEMP_T by hand"
    assert t is not None and 0.5 <= float(t) <= 4.0, f"FAILED temperature {t}"
    SAMPLER_TEMPERATURE = round(float(t), 4)
ENFORCE_EAGER = not CUDA_GRAPHS
OPTIONAL_KEYS = ("data.dataloader_num_workers", "actor_rollout_ref.rollout.seed", "actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode")
EXTRA_ARGS = []
assert SEED_KIND in ("order", "vllm"), f"FAILED SEED_KIND must be order or vllm, got {SEED_KIND}"
ENV_SEED = SEED if SEED_KIND == "order" else 0
if SEED != 0 and SEED_KIND == "vllm":
    EXTRA_ARGS.append(f"actor_rollout_ref.rollout.seed={SEED}")            # the seed of vLLM. env.seed (the maps) is set in the prepare cell
if SAMPLER_TEMPERATURE != 1.0:
    EXTRA_ARGS.append("actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode=processed_logprobs")     # the log-probabilities of the sampler after the temperature, needed by the sampler statistics and TIS
FAST_ENV = dict(FASTRL="1", QSAMPLER=QMAP[QMODE], QSAMPLER_SEED=str(SEED), QSAMPLER_VALIDATE="clean" if VALIDATE_CLEAN else "noisy", QSAMPLER_TIS="1" if TIS else "0", QSAMPLER_TIS_C=str(TIS_C), QSAMPLER_LEARNER_T=LEARNER_T,
                QSAMPLER_LOG=f"{RUN_DIR}/qsampler.jsonl", QSAMPLER_LOGRHO_FILE=f"{RUN_DIR}/logrho_hist.jsonl", QSAMPLER_ARCHIVE_DIR="", CRAFTAX_GAMES_FILE=f"{RUN_DIR}/games.csv", CRAFTAX_EXPLORE_FILE=f"{RUN_DIR}/explore_games.csv", EXPLORE_LOG="1")
print(f"experiment: mode {QMODE} (sampler {QMAP[QMODE]}), seed {SEED}, {UPDATES} updates, sampling temperature {SAMPLER_TEMPERATURE}, TIS {TIS}, CUDA graphs {CUDA_GRAPHS}, validation {'with the exact weights' if VALIDATE_CLEAN else 'with the noisy copy'}")
print(f"micro batches {MICRO_BATCH} and {LOGPROB_MICRO_BATCH} | files of the run in {RUN_DIR}")
'''
    c6 = c6.rstrip("\n") + "\n" + derived.replace("@@LIB_NAMES@@", repr(LIB_NAMES)).replace("@@MATCHED_T@@", repr(LIB_STUDY["matched_T"])).replace("@@SCHEDULES@@", repr(LIB_STUDY["schedules"]))
    cells[6]["source"] = lines_of(c6)

    # ---------------------------------------------------------------- the export cell (classic cell 11), the files of the fast runner go into the zip too
    c11 = text_of(cells[11])
    assert c11.startswith("# STOP AND SAVE."), "FAILED cell 11 of the classic notebook is not the export cell"
    last_line = 'print("Each model is a folder with config.json, model.safetensors and the tokenizer. Load it with  AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float16)")'
    c11 = sub(c11, last_line, last_line + "\n" + EXPORT_EXTRA, what="export cell")
    cells[11]["source"] = lines_of(c11)

    # ---------------------------------------------------------------- cell 8, split in prepare and run
    c8 = text_of(cells[8])
    split_at = '\ncmd = [VPY, "-m", "verl.trainer.main_ppo"] + args\n'
    assert c8.count(split_at) == 1, "FAILED the command line of the run cell was not found exactly once"
    prep, run = c8.split(split_at)
    run = split_at.lstrip("\n") + run
    prep = sub(prep, 'JAX_PLATFORMS="cpu")\nargs = [', 'JAX_PLATFORMS="cpu")\nenv.update(FAST_ENV)           # fast path and sampler noise, see the settings cell\nargs = [', what="env")
    assert prep.count('"env.seed=0"') == 1, "FAILED env.seed=0 must be in the command of the classic cell"
    prep = sub(prep, '"env.seed=0"', 'f"env.seed={ENV_SEED}"', what="env seed")      # 0 for SEED 0 (the original run), SEED for SEED_KIND order
    prep = sub(prep, '"trainer.n_gpus_per_node=2"', 'f"trainer.n_gpus_per_node={N_GPUS}"', what="number of GPUs")
    prep = sub(prep, "# before the run starts every override is compared with the config file",
               'print(f"GPUs {N_GPUS} (CUDA_VISIBLE_DEVICES={os.environ.get(\'CUDA_VISIBLE_DEVICES\', \'not set\')}) | vLLM share {GPU_MEM_UTIL} | elements per step {MAPS * N}, per GPU {MAPS * N / N_GPUS:g} | mini batch {MINI_BATCH}, per GPU {MINI_BATCH / N_GPUS:g}, micro batch {MICRO_BATCH}")\n'
               'assert (MAPS * N) % N_GPUS == 0, f"FAILED {MAPS * N} elements per step do not divide by {N_GPUS} GPUs, verl-agent would stop"\n'
               'assert MINI_BATCH % N_GPUS == 0 and (MINI_BATCH // N_GPUS) % MICRO_BATCH == 0, f"FAILED the mini batch {MINI_BATCH} per GPU must divide by the micro batch {MICRO_BATCH}, verl-agent would stop"\n'
               "# before the run starts every override is compared with the config file", what="gpu checks")
    prep = sub(prep, '"actor_rollout_ref.rollout.enforce_eager=True"', 'f"actor_rollout_ref.rollout.enforce_eager={ENFORCE_EAGER}"', what="eager")
    prep = sub(prep, '"actor_rollout_ref.rollout.temperature=1.0"', 'f"actor_rollout_ref.rollout.temperature={SAMPLER_TEMPERATURE}"', what="temperature")
    prep = sub(prep, "# before the run starts every override is compared with the config file", "args += EXTRA_ARGS\n# before the run starts every override is compared with the config file", what="extra args")
    prep = sub(prep, 'optional=("data.dataloader_num_workers",)', "optional=OPTIONAL_KEYS", what="optional")
    prep = sub(prep, '"MINI_BATCH": MINI_BATCH}', '"MINI_BATCH": MINI_BATCH, "QMODE": QMODE, "SEED": SEED, "TIS": TIS, "TIS_C": TIS_C, "CUDA_GRAPHS": CUDA_GRAPHS, "SAMPLER_TEMPERATURE": SAMPLER_TEMPERATURE, "TEMP_T": TEMP_T, "VALIDATE_CLEAN": VALIDATE_CLEAN, "LEARNER_T": LEARNER_T}', what="settings file")
    data_files = """
# the data files are written again here, because the number of rows must fit the MODE (a stress run leaves 4 train rows and 45 validation rows, the real run needs MAPS and VAL_ELEMENTS)
import pandas as pd
os.makedirs("/kaggle/working/data", exist_ok=True)
def rows(n, split):
    return pd.DataFrame([{"data_source": "text", "prompt": [{"role": "user", "content": ""}], "ability": "agent", "extra_info": {"split": split, "index": i}} for i in range(n)])
for _name, _n, _split in (("train", MAPS, "train"), ("val", VAL_ELEMENTS, "test")):
    rows(_n, _split).to_parquet(f"/kaggle/working/data/{_name}.parquet")
    assert len(pd.read_parquet(f"/kaggle/working/data/{_name}.parquet")) == _n
print("data files written", MAPS, "train rows,", VAL_ELEMENTS, "validation rows")
"""
    prep = "# PREPARE THE COMMAND. Everything of the run cell up to the command, nothing is started here. The cells of step 1 and step 3 use what this cell makes (args, env, the restored checkpoints).\n" + data_files + prep
    run_guard = """
_ck = [int(m.group(1)) for d in glob.glob(f"/kaggle/working/ckpt/{RUN_NAME}/global_step_*") if (m := re.search(r"global_step_(\\d+)$", d))]
assert (max(_ck) if _ck else 0) == DONE_UPDATES, "FAILED the checkpoints changed since the prepare cell (updates done " + str(DONE_UPDATES) + "), run the prepare cell again, it sets where the train maps go on"
if MODE != "real":
    print("NOTE MODE is", MODE, "so this is a short test run of", TOTAL_UPDATES, "updates. For the plan set MODE to real, run the settings and the prepare cells")
"""
    run = "# THE RUN. Starts verl-agent with the command of the cell before. Set QMODE and SEED in the settings cell first, run the settings and the prepare cells again after a change.\n" + run_guard + run

    base_cell = switched((HERE / "cells" / "baseline_cell_fast.py").read_text(encoding="utf-8"), "RUN_STEP1", "step 1 skipped (RUN_STEP1 is False)")
    noise_cell = switched((HERE / "cells" / "noise_cell.py").read_text(encoding="utf-8"), "RUN_STEP3", "step 3 skipped (RUN_STEP3 is False)")
    bench_cell = switched((HERE / "cells" / "bench_cell.py").read_text(encoding="utf-8"), "RUN_BENCH", "speed benchmark skipped (RUN_BENCH is False, it runs in the commits 13 and 14)")
    ast.parse(bench_cell)
    final_cell = switched(guarded_first_run((HERE / "cells" / "final_validation_cell.py").read_text(encoding="utf-8")), "RUN_FINAL", "final validation skipped (RUN_FINAL is False)")

    new_cells = [md(INTRO)] + cells[1:8]
    new_cells += [md("## Prepare the command\nRun this after the settings cell (and the data cell). It starts nothing."), code(prep),
                  md("## Step 1. The baseline and the archive\nValidates the start model with the exact weights, writes the archive of about 20,000 rows and prints success, stages, entropy, the share of answers at the 72-token limit and the messages per game."),
                  code(base_cell),
                  md("## Step 3. The noise of the quantized sampler without training\nReads the archive of step 1. Four configs, two controls each, on every answer token."),
                  code(noise_cell),
                  md("## Speed and memory of the noisy sampler (commits 13 and 14)\nTimes the clean model and the cases of the study, 10 repeats, mean and standard deviation. Skipped in the other commits. It can not stop the commit, a failure is printed and the run goes on."),
                  code(bench_cell),
                  md("## Step 4 and 5. The GRPO run\nThe sampler noise is applied when the weights are copied into vLLM (step 4, the patch), the run is the plan of the 5 modes and 2 seeds."),
                  code(run)]
    new_cells += cells[9:]
    new_cells += [md("## Final validation of a finished run\nRun it after the run has ended or has been stopped and the cleanup cell has freed the GPUs. 135 games with the exact weights."), code(final_cell)]
    new_cells += [md("## The other runs of the commit\nWhen COMMIT in the settings cell is 1 to 4 the commit has 2 or 3 runs. The cells above made the first one. This cell makes the others (settings, prepare, run, export, cleanup and final validation again for each)."),
                  code(driver_cell(HERE))]
    nb["cells"] = new_cells
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------------------------------------------------------------- the second notebook, the seed check (setup cells, settings with MODE real, prepare, seed check cell)
    seed_cell = (HERE / "cells" / "seed_check_cell.py").read_text(encoding="utf-8")
    ast.parse(seed_cell)
    cc = copy.deepcopy(cells[1:8])
    cc[5]["source"] = lines_of(sub_line(text_of(cc[5]), 'MODE = "stress"', 'MODE = "real"                  # the seed check needs the real validation (135 elements)', "seed check settings"))
    assert text_of(cc[5]).count("MODE = \"real\"") >= 1 and "THE EXPERIMENT" in text_of(cc[5]), "FAILED cell 6 of the seed check notebook is not the settings cell"
    check_cells = [md(SEED_INTRO)] + cc + [md("## Prepare the command\nRun this after the settings cell. It starts nothing."), code(prep),
                                           md("## Seed check\nOne validation of the start model for each vLLM seed. About one hour for 8 seeds."), code(seed_cell)]
    check_nb = dict(nb, cells=check_cells)
    OUT_CHECK.write_text(json.dumps(check_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return nb


if __name__ == "__main__":
    nb = build()
    print("wrote", OUT, "|", len(nb["cells"]), "cells |", round(OUT.stat().st_size / 1e3), "KB")
