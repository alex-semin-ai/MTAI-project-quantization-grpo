"""Tests of kaggle_grpo_fast_quant.ipynb, without Kaggle, ray, vLLM or a GPU. The paths of the notebook (/kaggle/working, /tmp/verl-agent) are replaced by folders of a temp directory.
  1  every code cell compiles, the classic notebook is unchanged, the notebook has the cells in the order of the plan
  2  the cell that writes the modules writes exactly the files of this folder (bytes), and the patch script written by the notebook patches a copy of verl-agent
  3  the settings cell and the prepare cell run for every QMODE (control, q8, q4, q8e, q4e, q4m, gauss, temp), the command line has the right overrides and every override is a key of the
     config file of verl-agent (checked by preflight against ppo_trainer.yaml of the clone), and nothing is started
  4  the baseline cell and the final validation cell run to the point where they would start verl-agent (dry run), their commands are right
Run  python tests/test_notebook_fast.py --verl-clone DIR      DIR is an unpatched checkout of the pinned verl-agent commit."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import types as _types
_pd = _types.ModuleType("pandas")
_files = {}


class _DF:
    def __init__(self, rows_):
        self.n = len(rows_)

    def to_parquet(self, path):
        _files[path] = self.n

    def __len__(self):
        return self.n


_pd.DataFrame = _DF
_pd.read_parquet = lambda path: _DF([0] * _files[path])
sys.modules["pandas"] = _pd                  # the real pandas needs pyarrow to write parquet, this computer has none

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLASSIC_DIR = ROOT.parent / "grpo"
FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else "   " + str(detail)))
    if not ok:
        FAILED.append(name)


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


CLONE = arg("--verl-clone")
MODEL = Path(arg("--model", str(ROOT.parent / "artifacts" / "models" / "gpt2_5m_start")))
NB = json.loads((ROOT / "kaggle_grpo_fast_quant.ipynb").read_text(encoding="utf-8"))
CLASSIC_NB_PATH = CLASSIC_DIR / "kaggle_grpo_verl_agent.ipynb"
cells = NB["cells"]


def src(i):
    return "".join(cells[i]["source"])


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- 1 structure
heads = [src(i).strip().splitlines()[0][:70] if src(i).strip() else "" for i in range(len(cells))]
ok = True
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        try:
            compile(src(i), f"cell{i}", "exec")
        except SyntaxError as e:
            ok = False
            print("syntax error in cell", i, e)
check("every code cell of the fast notebook compiles", ok)
check("the notebook has the classic cells plus 4 new code cells (prepare, step 1, step 3, the speed benchmark, final) and the run cell", sum(c["cell_type"] == "code" for c in cells) == 19, [c["cell_type"] for c in cells])
idx = {k: next(i for i, h in enumerate(heads) if h.startswith(k)) for k in ("# PREPARE THE COMMAND", "# STEP 1 OF THE PLAN", "# STEP 3 OF THE PLAN", "# THE RUN.", "# FINAL VALIDATION")}
check("the order is prepare, step 1, step 3, run, and the final validation at the end", idx["# PREPARE THE COMMAND"] < idx["# STEP 1 OF THE PLAN"] < idx["# STEP 3 OF THE PLAN"] < idx["# THE RUN."] < idx["# FINAL VALIDATION"], idx)
check("the prepare cell starts no process and the run cell does", "Popen" not in src(idx["# PREPARE THE COMMAND"]) and "Popen" in src(idx["# THE RUN."]))
classic_before = hashlib.sha256(CLASSIC_NB_PATH.read_bytes()).hexdigest()
check("the classic notebook is still the one in the manifest", classic_before == json.loads((HERE / "classic_manifest.json").read_text(encoding="utf-8")).get("kaggle_grpo_verl_agent.ipynb"))

# ---------------------------------------------------------------------------------------------------------------------------------------------------------- 2 the modules
T = Path(tempfile.mkdtemp(prefix="nb_fast_test_"))
W = T / "working"
W.mkdir()


def fix(text):
    return text.replace("/kaggle/working/grpo", "@GRPO@").replace("/kaggle/working", str(W).replace("\\", "/")).replace("@GRPO@", str(W / "grpo").replace("\\", "/"))


ns = {}
exec(compile(fix(src(1)), "cell1", "exec"), ns)                 # the imports
exec(compile(fix(src(4)), "cell4", "exec"), ns)                 # writes the modules into W/grpo
written = ns["FILES"]
same = all((W / "grpo" / rel).read_bytes() == text.encode("utf-8") for rel, text in written.items())
check(f"the modules cell wrote {len(written)} files and every file has the bytes of its source", same)
for rel in ("qsampler_hook.py", "quant_sampler.py", "archive_io.py", "ptq_lib.py", "patch_verl_agent_fast.py", "measure_noise.py", "baseline_report.py", "lib_backends.py", "pilot/5m_sensitivity_W4.csv", "patch_verl_agent.py"):
    check(f"  {rel} is in the written files", rel in written)
for rel in ("qsampler_hook.py", "quant_sampler.py", "archive_io.py", "patch_verl_agent_fast.py", "measure_noise.py", "baseline_report.py"):
    check(f"  {rel} equals the file of this folder", written[rel] == (ROOT / rel).read_text(encoding="utf-8"))
if CLONE:
    work = T / "verl"
    work.mkdir()
    for d in ("verl", "agent_system"):
        shutil.copytree(Path(CLONE) / d, work / d)
    r = subprocess.run([sys.executable, str(W / "grpo" / "patch_verl_agent_fast.py"), str(work)], capture_output=True, text=True)
    check("the patch script written by the notebook patches a copy of verl-agent (20 classic and 29 fast)", r.returncode == 0 and "20 classic patches, 20 applied now | 29 fast patches, 29 applied now" in r.stdout, (r.stdout[-300:], r.stderr[-500:]))
    r2 = subprocess.run([sys.executable, str(W / "grpo" / "patch_verl_agent_fast.py"), str(work), "--check"], capture_output=True, text=True)
    check("check mode after patching says everything is applied", r2.returncode == 0 and "not applied" not in r2.stdout)
    YAML = str(Path(CLONE) / "verl" / "trainer" / "config" / "ppo_trainer.yaml")
else:
    YAML = ""
    print("SKIP the patch script run, give --verl-clone")

# ---------------------------------------------------------------------------------------------------------------------------------------------------------- 3 settings and prepare
try:
    import yaml  # noqa: F401
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False
    print("SKIP the check of the overrides against the config file, PyYAML is not installed")
sys.path.insert(0, str(CLASSIC_DIR))


def run_cells(qmode, extra=None, mode="real", seed=0, tis=False, cuda_graphs=True, temp_t=None, seed_kind=None):
    g = {}
    exec(compile(fix(src(1)), "cell1", "exec"), g)
    g.update(MODEL_KEY="hs32", MODEL_SRC=str(MODEL), MODEL_DIR=str(MODEL), cfg=json.load(open(MODEL / "config.json")), BUNDLE=str(T / "bundle"), GAME_PYTHON=sys.executable, VENV=str(T / "venv"), VPY=sys.executable)
    s6 = fix(src(6)).replace('MODE = "stress"', f'MODE = "{mode}"').replace('QMODE = "control"', f'QMODE = "{qmode}"').replace("SEED = 0 ", f"SEED = {seed} ").replace("TIS = False ", f"TIS = {tis} ").replace("CUDA_GRAPHS = True ", f"CUDA_GRAPHS = {cuda_graphs} ")
    if temp_t is not None:
        s6 = s6.replace("TEMP_T = None ", f"TEMP_T = {temp_t} ")
    if seed_kind is not None:
        s6 = s6.replace('SEED_KIND = "order" ', f'SEED_KIND = "{seed_kind}" ')
    exec(compile(s6, "cell6", "exec"), g)
    prep = fix(src(idx["# PREPARE THE COMMAND"])).replace("/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml", YAML.replace("\\", "/") or "/nonexistent.yaml")
    g["MODEL_SRC"] = str(MODEL)
    exec(compile(prep, "prepare", "exec"), g)
    return g


class Frame:
    def __init__(self, n=0):
        self.n = n

    def to_parquet(self, p):
        Path(p).write_text("x")


for qmode in ("control", "q8", "q4", "q8e", "q4e", "q4m", "gauss"):
    g = run_cells(qmode)
    a = g["args"]
    exp_ok = (f"actor_rollout_ref.rollout.enforce_eager=False" in a and "actor_rollout_ref.rollout.temperature=1.0" in a and "env.seed=0" in a and f"trainer.total_epochs=20" in a
              and "data.train_batch_size=8" in a and "data.val_batch_size=135" in a and "trainer.test_freq=5" in a and f"env.rollout.n=30" in a and "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=64" in a)
    check(f"QMODE {qmode}. the command has the plan's settings (20 updates, validation every 5 on 135 elements, group 10, micro batch 64, CUDA graphs on)", exp_ok, [x for x in a if "total_epochs" in x or "test_freq" in x or "val_batch" in x or "enforce" in x])
    e = g["env"]
    want = {"control": "off", "q8": "int8", "q4": "int4g64", "q8e": "int8e", "q4e": "int4g64e", "q4m": "int4g64m", "gauss": "gauss_int4g64"}[qmode]
    check(f"QMODE {qmode}. the environment of the run has FASTRL=1 and QSAMPLER={want}", e.get("FASTRL") == "1" and e.get("QSAMPLER") == want and e.get("QSAMPLER_VALIDATE") == "clean", {k: v for k, v in e.items() if k.startswith(("FASTRL", "QSAMPLER"))})
    check(f"QMODE {qmode}. the run name has the mode and the seed", g["RUN_NAME"] == f"fast_{qmode}_s0_hs32_g10_lr1e-05", g["RUN_NAME"])
    if HAVE_YAML and YAML:
        from preflight import check_overrides  # noqa: E402
        fixed, problems = check_overrides(a, YAML, optional=g["OPTIONAL_KEYS"])
        check(f"QMODE {qmode}. every override is a key of the config file of verl-agent", not problems, problems)
g = run_cells("temp", temp_t=1.17, seed=1)
a = g["args"]
check("QMODE temp, seed 1 (SEED_KIND order). temperature 1.17, env.seed 1 (another order of the same training maps), no vLLM seed key, processed log-probabilities for the sampler statistics", "actor_rollout_ref.rollout.temperature=1.17" in a and "env.seed=1" in a and "env.seed=0" not in a
      and not any("rollout.seed" in x for x in a) and any("logprobs_mode=processed_logprobs" in x for x in a) and g["env"]["QSAMPLER"] == "temp", [x for x in a if "seed" in x or "logprobs" in x or "temperature" in x])
check("QMODE temp, the validation temperature stays 1.0", "actor_rollout_ref.rollout.val_kwargs.temperature=1.0" in a)
gv = run_cells("control", seed=1, seed_kind="vllm")
check("SEED_KIND vllm. env.seed stays 0 and the vLLM seed key is set (the old, unsafe way)", "env.seed=0" in gv["args"] and any(x.endswith("rollout.seed=1") for x in gv["args"]), [x for x in gv["args"] if "seed" in x])
go = run_cells("control", seed=1)
check("SEED_KIND order (default). env.seed is SEED and the run name has the seed", "env.seed=1" in go["args"] and go["RUN_NAME"] == "fast_control_s1_hs32_g10_lr1e-05" and go["ENV_SEED"] == 1, go["RUN_NAME"])
try:
    run_cells("control", seed_kind="nonsense")
    check("an unknown SEED_KIND stops with a clear message", False)
except AssertionError as e:
    check("an unknown SEED_KIND stops with a clear message", "SEED_KIND must be" in str(e))
try:
    run_cells("temp")
    check("QMODE temp without a temperature stops with a clear message", False)
except AssertionError as e:
    check("QMODE temp without a temperature stops with a clear message", "matched_temperature" in str(e) or "TEMP_T" in str(e), str(e)[:150])
for lib_case in ("tn_int8_pc", "gauss_tn_fp8_e4m3_pc"):
    g = run_cells(lib_case)
    check(f"QMODE {lib_case} (a library case) passes the pre-flight in the python of the run and sets QSAMPLER to its name", g.get("_pf") is not None and g["_pf"].returncode == 0
          and g["env"].get("QSAMPLER") == lib_case and g["RUN_NAME"] == f"fast_{lib_case}_s0_hs32_g10_lr1e-05", (g["env"].get("QSAMPLER"), getattr(g.get("_pf"), "stderr", "")[-200:]))
try:
    import torchao  # noqa: F401
    HAVE_AO = True
except Exception:
    HAVE_AO = False
    print("SKIP the pre-flight of torchao cases (token table, MLP), torchao is not installed in this python")
if HAVE_AO:
    for lib_case in ("ao_int3_g32_emb", "ao_int3_g32_mlp", "gauss_ao_int3_g32_emb", "ao_int4_g64e", "ao_int3_g32_attn"):
        g = run_cells(lib_case)
        check(f"QMODE {lib_case} passes the pre-flight with a tensor that the case really changes (review finding of 2026-12-04)", g.get("_pf") is not None and g["_pf"].returncode == 0, getattr(g.get("_pf"), "stderr", "")[-300:])
g = run_cells("q4")
check("an own case (q4) does not run the library pre-flight", g.get("_pf") is None)
try:
    run_cells("not_a_case")
    check("an unknown QMODE stops with a clear message", False)
except AssertionError as e:
    check("an unknown QMODE stops with a clear message", "QMODE must be one of" in str(e), str(e)[:120])
check("the library case names are known to the settings cell (23 cases and their gauss controls)", "ao_int4_g64" in src(6) and "gauss_ao_int4_g64" in src(6) and "mo_fp8_2d" in src(6))
export_cell = next(src(i) for i in range(len(cells)) if src(i).startswith("# STOP AND SAVE."))
check("the export cell adds games.csv, explore_games.csv, qsampler.jsonl, logrho_hist.jsonl and the four bench_speed files to the zip", '"games.csv", "explore_games.csv", "qsampler.jsonl", "logrho_hist.jsonl", "bench_speed.csv", "bench_speed.json", "bench_speed.md", "bench_speed_log.txt"' in export_cell and "ZipFile(report[\"zip\"], \"a\"" in export_cell)
with tempfile.TemporaryDirectory() as ed:                                   # the added lines run on a made-up zip
    import zipfile as _zipfile
    zp = Path(ed) / "run.zip"
    with _zipfile.ZipFile(zp, "w") as z0:
        z0.writestr("myrun/stats.csv", "x")
    rd = Path(ed) / "runs" / "myrun"
    rd.mkdir(parents=True)
    (rd / "games.csv").write_text("g")
    (rd / "qsampler.jsonl").write_text("q")
    extra = export_cell[export_cell.index("# The fast runner writes three files"):]
    exec(compile(extra, "export_extra", "exec"), {"os": os, "report": {"zip": str(zp)}, "RUN_DIR": str(rd), "RUN_NAME": "myrun"})
    names = sorted(_zipfile.ZipFile(zp).namelist())
    check("the added lines put the files that exist into the zip, in the folder of the run, and skip the others", names == ["myrun/games.csv", "myrun/qsampler.jsonl", "myrun/stats.csv"], names)
check("the environment cell installs torchao pinned and without dependencies", "torchao==0.13.0" in src(5) and "--no-deps torchao" in src(5))
g = run_cells("q4", tis=True, cuda_graphs=False)
check("TIS on and CUDA graphs off are in the command and the environment", "actor_rollout_ref.rollout.enforce_eager=True" in g["args"] and g["env"]["QSAMPLER_TIS"] == "1", g["env"].get("QSAMPLER_TIS"))
g = run_cells("control", mode="stress")
check("stress mode keeps the stress sizes (2 updates, 60 steps) and the run name of the mode", "trainer.total_epochs=2" in g["args"] and "env.max_steps=60" in g["args"] and g["RUN_NAME"] == "stress_control_hs32", g["RUN_NAME"])

# ---------------------------------------------------------------------------------------------------------------------------------------------------------- 4 step 1 and the final validation, dry runs
g = run_cells("control")
g["BASELINE_DRY_RUN"] = True
exec(compile(fix(src(idx["# STEP 1 OF THE PLAN"])).replace("/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml", YAML.replace("\\", "/") or "/nonexistent.yaml"), "baseline", "exec"), g)
bc = g["cmd"]
check("step 1 builds a validation-only command that writes the archive", "trainer.val_only=True" in bc and "trainer.val_before_train=True" in bc and g["base_env"]["QSAMPLER_ARCHIVE_DIR"].endswith("baseline_hs32/archive")
      and g["base_env"]["QSAMPLER"] == "off", [x for x in bc if "trainer" in x][:6])
check("step 1 uses 135 validation elements", "data.val_batch_size=135" in bc)
os.makedirs(g["CKPT"] + "/global_step_1", exist_ok=True)
(W / "data").mkdir(exist_ok=True)          # the data cell of the notebook makes this folder
g["FINAL_DRY_RUN"] = True
g["FINAL_ALLOW_PARTIAL"] = True
exec(compile(fix(src(idx["# FINAL VALIDATION"])).replace("/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml", YAML.replace("\\", "/") or "/nonexistent.yaml"), "final", "exec"), g)
fc = g["cmd"]
check("the final validation loads the latest checkpoint, plays 405 elements, validates once, saves nothing", "trainer.resume_mode=auto" in fc and "data.val_batch_size=405" in fc and "trainer.val_only=True" in fc and "trainer.save_freq=-1" in fc
      and g["final_env"]["QSAMPLER"] == "off" and g["final_env"]["QSAMPLER_ARCHIVE_DIR"] == "", [x for x in fc if "val" in x or "resume" in x])
check("the final validation keeps the checkpoint folder of the run", any(x.startswith("trainer.default_local_dir=") and x.endswith("fast_control_s0_hs32_g10_lr1e-05") for x in fc))

# the switches for Save and Run All
settings_text = src(6)
check("the settings cell defines the three switches, on in the real mode only", all(f'{f} = MODE == "real"' in settings_text for f in ("RUN_STEP1", "RUN_STEP3", "RUN_FINAL")))
for flag, marker in (("RUN_STEP1", "# STEP 1 OF THE PLAN"), ("RUN_STEP3", "# STEP 3 OF THE PLAN"), ("RUN_FINAL", "# FINAL VALIDATION")):
    g2 = {flag: False}
    exec(compile(src(idx[marker]), "skipped", "exec"), g2)
    check(f"{flag} = False skips its cell and defines nothing", set(g2) - {"__builtins__", flag} == set(), sorted(set(g2)))

# the run list (COMMIT 1 to 4) and its last cell
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_list as _rl
code_texts = [src(i) for i in range(len(cells)) if cells[i]["cell_type"] == "code"]
found = _rl.find_sources(code_texts)
check("the run list finds all 7 cells of a run in the notebook", sorted(found) == sorted(_rl.ORDER), sorted(found))
check("each marker matches exactly one cell", all(sum(t.lstrip().startswith(m) for t in code_texts) == 1 for m in _rl.MARKERS.values()), {k: sum(t.lstrip().startswith(m) for t in code_texts) for k, m in _rl.MARKERS.items()})
check("the last cell of the notebook packs the output and runs the run list", src(len(cells) - 1).startswith("# PACK THE OUTPUT AND RUN THE OTHER RUNS") and "run_list.drive(" in src(len(cells) - 1) and "after_run=pack_now" in src(len(cells) - 1))
_last = src(len(cells) - 1)
check("the last cell has the pack functions and the restore script inside, so no extra file is needed", "def pack_all(" in _last and "def build_model_archives(" in _last and "RESTORE_SCRIPT = " in _last and "def pack_now()" in _last)
with tempfile.TemporaryDirectory() as _wd:                                # the cell runs on a made-up Kaggle folder (the paths of the cell are /kaggle/working, so the pack call is redirected)
    _ns = {"COMMIT": 99, "RUNS": [("control", 1)], "MODE": "real", "QMODE": "control", "SEED": 1, "RUN_NAME": "fast_control_s1", "SESSION_HOURS": 12.0, "MIN_HOURS_LEFT": 3.5,
           "get_ipython": lambda: types.SimpleNamespace(user_ns={})}
    _text = _last.replace('"/kaggle/working/grpo"', repr(str(Path(_wd) / "grpo"))).replace('pack_all("/kaggle/working"', "pack_all(" + repr(_wd))
    (Path(_wd) / "runs" / "fast_control_s1").mkdir(parents=True)
    (Path(_wd) / "runs" / "fast_control_s1" / "stats.csv").write_text("x")
    (Path(_wd) / "ckpt" / "fast_control_s1" / "global_step_20").mkdir(parents=True)
    (Path(_wd) / "ckpt" / "fast_control_s1" / "global_step_20" / "m.pt").write_bytes(b"abc" * 1000)
    exec(compile(_text, "last cell", "exec"), _ns)
    _names = sorted(os.listdir(_wd))
    check("the last cell makes results, model part, manifest and restore script for the commit", {"results_commit99.zip", "models_commit99_part01.zip", "models_commit99_manifest.json", "restore_models.py"} <= set(_names), _names)
hook_start = settings_text.index("PLAN = {")
_i = settings_text.index('if "_NEXT_RUN"', hook_start)
hook_end = settings_text.index("RUN_STEP1 = RUN_STEP3 = False", _i) + len("RUN_STEP1 = RUN_STEP3 = False")
hook = settings_text[hook_start:hook_end]
expected = {1: [("control", 0), ("q8", 0), ("q4", 0)], 2: [("gauss", 0), ("temp", 0)], 3: [("control", 1), ("q8", 1), ("q4", 1)], 4: [("gauss", 1), ("temp", 1)]}
for c in (0, 1, 2, 3, 4):
    gg = {"QMODE": "control", "SEED": 0, "RUN_STEP1": True, "RUN_STEP3": True}
    exec(compile(hook.replace("COMMIT = 0", f"COMMIT = {c}", 1), "hook", "exec"), gg)
    want = expected.get(c, [])
    ok = gg["RUNS"] == want and (not want or (gg["QMODE"], gg["SEED"]) == want[0]) and (gg["RUN_STEP1"] is (c <= 1))
    check(f"COMMIT {c}, runs {gg['RUNS']}, first {gg['QMODE']} {gg['SEED']}, step 1 and 3 {'on' if gg['RUN_STEP1'] else 'off'}", ok)
check("the 4 commits together are the 10 runs of the plan, each mode twice", sorted(x for v in expected.values() for x in v) == sorted((m, s) for m in ("control", "q8", "q4", "gauss", "temp") for s in (0, 1)))
gg = {"QMODE": "control", "SEED": 0, "RUN_STEP1": True, "RUN_STEP3": True, "_NEXT_RUN": ("temp", 1)}
exec(compile(hook, "hook", "exec"), gg)
check("_NEXT_RUN sets the mode and the seed and turns steps 1 and 3 off", (gg["QMODE"], gg["SEED"], gg["RUN_STEP1"], gg["RUN_STEP3"]) == ("temp", 1, False, False))
check("the first cell sets the start time of the session", src(1).startswith("import time as _time\nCOMMIT_T0"))

# the seed check notebook and its cell (dry run, no process is started)
CHECK_NB = json.loads((ROOT / "kaggle_seed_check.ipynb").read_text(encoding="utf-8"))
ccells = ["".join(c["source"]) for c in CHECK_NB["cells"]]
check("the seed check notebook has the setup cells, the prepare cell and the seed check cell as the last cell", ccells[-1].startswith("# SEED CHECK.") and any(c.startswith("# PREPARE THE COMMAND") for c in ccells)
      and any(c.startswith("# settings. MODE chooses") for c in ccells))
check("the seed check settings have MODE real", any(c.startswith("# settings. MODE chooses") and '\nMODE = "real"' in c for c in ccells))
check("the seed check notebook has no run cell and no step 1, 3 or final cell", not any(c.startswith(("# THE RUN.", "# STEP 1", "# STEP 3", "# FINAL VALIDATION", "# STOP AND SAVE")) for c in ccells))
g = run_cells("control")
g["SEED_CHECK_DRY_RUN"] = True
seed_src = fix(ccells[-1]).replace("/tmp/verl-agent/verl/trainer/config/ppo_trainer.yaml", YAML.replace("\\", "/") or "/nonexistent.yaml")
exec(compile(seed_src, "seedcheck", "exec"), g)
c0, c3 = g["command_for"](0), g["command_for"](3)
check("seed 0 has no vLLM seed key (as in the runs of seed 0), seed 3 has +actor_rollout_ref.rollout.seed=3 once", not any("rollout.seed" in x for x in c0) and sum(x == "+actor_rollout_ref.rollout.seed=3" for x in c3) == 1, [x for x in c3 if "seed" in x])
check("every pass validates only and plays the same maps (env.seed=0, val_only, no checkpoint, 135 elements)", all("trainer.val_only=True" in c and "env.seed=0" in c and "trainer.save_freq=-1" in c and "data.val_batch_size=135" in c for c in (c0, c3)))
e5 = g["env_for"](5)
check("each pass has its own stats, games and archive files and the sampler is off", e5["QSAMPLER"] == "off" and e5["CRAFTAX_STATS_FILE"].endswith("stats_s5.csv") and e5["QSAMPLER_ARCHIVE_DIR"].endswith("archive_s5") and e5["CRAFTAX_GAMES_FILE"].endswith("games_s5.csv"))
check("8 seeds, 0 to 7", g["SEEDS"] == list(range(8)))
import archive_io as _aio  # the module of the temp folder was put on the path by the cells above
_dir = Path(g["CHECK_DIR"]) / "archive_s9"
_dir.mkdir(parents=True, exist_ok=True)
_w = _aio.ArchiveWriter(str(_dir / "val_archive_001.npz"), response_len=72)
_w.add(0, [0, 1, 2, 3], [[1, 2], [1, 2], [1, 2], [1, 2]], [[7, 8, 9], [7, 8, 9], [5] * 10, [6] * 72], [[-0.1, -0.1, -0.1], [-0.2, -0.2, -0.2], [-1.0] * 10, [-2.0] * 72], [True, True, True, False])
_w.close()
an = g["archive_numbers"](str(_dir))
check("archive numbers over the active rows (3 rows, lengths 3, 3, 10)", an["rows"] == 3 and abs(an["mean_answer_len"] - 16 / 3) < 1e-6 and abs(an["share_short"] - 2 / 3) < 1e-6 and abs(an["top_answer_share"] - 2 / 3) < 1e-6, an)
check("minus the mean log-probability is over the tokens of the active rows", abs(an["mean_minus_logprob"] - (0.3 + 0.6 + 10.0) / 16) < 1e-4, an)
_stats = Path(g["CHECK_DIR"]) / "stats_s9.csv"
_stats.write_text("tag,time,games,mean_stages,win_rate,mean_team_return,mean_steps,update,stage1_rate,stage2_rate\nval,1,45,2.5,0,4.0,150,0,0.9,0.6\n", encoding="utf-8")
sn = g["stats_numbers"](str(_stats))
check("stats numbers read the last validation line", sn["games"] == 45 and sn["mean_stages"] == 2.5 and sn["team_return"] == 4.0, sn)
check("no stats file gives None", g["stats_numbers"](str(Path(g["CHECK_DIR"]) / "missing.csv")) is None)

# review of 2026-12-06. a failed first run must not stop the run list, a failed later run or a one-run commit still raises
import make_fast_notebook as _mfn
check("the final validation cell of the notebook is guarded for the first run of a list", "THE FIRST RUN OF THIS COMMIT FAILED HERE" in src(idx["# FINAL VALIDATION"]))
_guarded = _mfn.guarded_first_run("# comment\nassert False, 'boom'\n")


def _runs_guarded(ns):
    try:
        exec(compile(_guarded, "guarded", "exec"), ns)
        return "went on"
    except AssertionError:
        return "raised"


check("first run of a commit with 3 runs. the error is printed and the notebook goes on", _runs_guarded({"RUNS": [1, 2, 3]}) == "went on")
check("run 2 or 3 of a list (_NEXT_RUN is set) raises, the run list catches it", _runs_guarded({"RUNS": [1, 2, 3], "_NEXT_RUN": ("q4", 0)}) == "raised")
check("a commit with one run raises", _runs_guarded({"RUNS": [1]}) == "raised" and _runs_guarded({"RUNS": []}) == "raised")
check("MIN_HOURS_LEFT is 3.5 in the settings cell", "MIN_HOURS_LEFT = 3.5" in src(idx["# SETTINGS"]) if "# SETTINGS" in idx else "MIN_HOURS_LEFT = 3.5" in "\n".join(code_texts))

# the speed benchmark cell (commits 13 and 14)
bench_i = next(i for i in range(len(cells)) if src(i).startswith("# SPEED AND MEMORY OF THE NOISY SAMPLER"))
check("the benchmark cell sits after step 3 and before the GRPO run", idx["# STEP 3 OF THE PLAN"] < bench_i < idx["# THE RUN."], (idx, bench_i))
check("the settings cell turns the benchmark on only for the real mode in the commits 13 and 14", 'RUN_BENCH = MODE == "real" and COMMIT in (13, 14)' in settings_text)
check("bench_speed.py is one of the files written by the modules cell", "bench_speed.py" in written and written["bench_speed.py"] == (ROOT / "bench_speed.py").read_text(encoding="utf-8"))
check("RUN_BENCH = False skips the cell and defines nothing", (lambda g2: (exec(compile(src(bench_i), "skipped", "exec"), g2), set(g2) - {"__builtins__", "RUN_BENCH"} == set())[1])({"RUN_BENCH": False}))


def _run_bench_cell(fake_script_text, extra=None):
    """Runs the benchmark cell with its paths in a temp folder and bench_speed.py replaced by a fake script. Returns (raised, printed text, run folder)."""
    import contextlib
    import io
    B = Path(tempfile.mkdtemp(prefix="bench_cell_test_"))
    (B / "grpo").mkdir()
    (B / "grpo" / "bench_speed.py").write_text(fake_script_text, encoding="utf-8")
    shutil.copy(ROOT / "cell_progress.py", B / "grpo" / "cell_progress.py")
    text = src(bench_i).replace("/kaggle/working/grpo", str(B / "grpo").replace("\\", "/")).replace("/kaggle/working", str(B).replace("\\", "/"))
    run_dir = B / "run"
    run_dir.mkdir()
    g2 = {"RUN_BENCH": True, "RUN_NAME": "fast_test", "RUN_DIR": str(run_dir), "MODEL_DIR": "model_dir"}
    g2.update(extra or {})
    buf = io.StringIO()
    raised = None
    with contextlib.redirect_stdout(buf):
        try:
            exec(compile(text, "bench_cell", "exec"), g2)
        except BaseException as e:
            raised = repr(e)
    return raised, buf.getvalue(), run_dir


FAKE_OK = """import sys, os
out = sys.argv[sys.argv.index("--out") + 1]
print("[00:00:01] 5 repeats | 3/6 runs, about 0.1 min left", flush=True)
for n in ("bench_speed.csv", "bench_speed.json", "bench_speed.md", "bench_speed_log.txt"):
    open(os.path.join(out, n), "w").write("x " + n)
print("done")
"""
raised, out, rd = _run_bench_cell(FAKE_OK)
check("a working benchmark copies its four files into the run folder", raised is None and all((rd / n).exists() for n in ("bench_speed.csv", "bench_speed.json", "bench_speed.md", "bench_speed_log.txt")), (raised, out[-300:]))
raised, out, rd = _run_bench_cell("import sys\nprint('boom')\nsys.exit(3)\n")
check("a failing benchmark prints the failure and does NOT raise, so the GRPO run goes on", raised is None and "THE SPEED BENCHMARK FAILED" in out and not (rd / "bench_speed.csv").exists(), (raised, out[-300:]))
raised, out, rd = _run_bench_cell("raise SystemExit('no gpu')\n")
check("a benchmark that dies at once does not raise either", raised is None and "THE SPEED BENCHMARK FAILED" in out, (raised, out[-300:]))

raised, out, rd = _run_bench_cell(FAKE_OK, {"VPY": "no_such_python_for_the_test"})
check("the benchmark cell starts the python of the run (VPY), a missing VPY python is a printed failure and not a raise", raised is None and "THE SPEED BENCHMARK FAILED" in out and not (rd / "bench_speed.csv").exists(), (raised, out[-300:]))
raised, out, rd = _run_bench_cell(FAKE_OK, {"VPY": sys.executable})
check("with VPY set to a working python the benchmark files are copied", raised is None and (rd / "bench_speed.json").exists(), (raised, out[-300:]))
print()
print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
