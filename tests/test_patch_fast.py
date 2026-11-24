"""Tests of patch_verl_agent_fast.py. They apply the classic patches and the fast patches to a COPY of the pinned verl-agent commit and then check the result, without ray,
vLLM or a GPU. What is checked
  1  every patch applies (20 classic patch entries, 27 fast entries), a second run changes nothing, --check reports everything as applied, and every changed file compiles
  2  the patched FSDPVLLMShardingManager (extracted from the patched source and run with fakes for vLLM) copies the weights once per policy version, keeps vLLM awake,
     sleeps only in release(), copies again after a version change, after a sleep, and when the mode changes from train to val with a clean validation, and applies the noise
  3  the patched worker methods (generate_sequences sets the mode and skips the cache clearing, rollout_release, update_actor and load_checkpoint count versions)
  4  the patched DataParallelPPOActor._forward_micro_batch gives the same log-probabilities and entropies with the sliced head as without it (a real GPT-2 on the CPU)
  5  the classic folder (experiment_results/grpo) is unchanged since the manifest tests/classic_manifest.json was made
Run  python tests/test_patch_fast.py --verl-clone DIR      DIR is an unpatched checkout of verl-agent commit 20bd331bdbc9026a5668e11362178e10ab7400c8 (it has verl/ and agent_system/).
Add  --update-manifest  to accept the present state of the classic folder as the new reference."""
import ast
import hashlib
import json
import os
import py_compile
import shutil
import sys
import tempfile
import types
import typing
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import patch_verl_agent_fast as pf  # noqa: E402
import qsampler_hook as qh  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else "   " + str(detail)))
    if not ok:
        FAILED.append(name)


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


CLONE = arg("--verl-clone")
CLASSIC = Path(arg("--classic-dir", str(ROOT.parent / "grpo")))
MODEL_DIR = Path(arg("--model", str(ROOT.parent / "artifacts" / "models" / "gpt2_5m_start")))
assert CLONE, "give --verl-clone DIR"

# ------------------------------------------------------------------------------------------------------------------------------------------------ 5 the classic folder is untouched
def tree_hashes(folder):
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            out[str(p.relative_to(folder)).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


manifest = HERE / "classic_manifest.json"
if "--update-manifest" in sys.argv or not manifest.exists():
    manifest.write_text(json.dumps(tree_hashes(CLASSIC), indent=1), encoding="utf-8")
    print("INFO classic manifest written,", len(json.loads(manifest.read_text(encoding="utf-8"))), "files")
ref = json.loads(manifest.read_text(encoding="utf-8"))
now = tree_hashes(CLASSIC)
check("the classic runner folder is unchanged since the manifest (files, bytes)", now == ref, {k: (ref.get(k), now.get(k)) for k in set(ref) | set(now) if ref.get(k) != now.get(k)})

# ------------------------------------------------------------------------------------------------------------------------------------------------ 1 apply, twice, check, compile
work = Path(tempfile.mkdtemp(prefix="verl_fast_test_"))
for d in ("verl", "agent_system"):
    shutil.copytree(Path(CLONE) / d, work / d)
classic_rep, fast_rep = pf.apply(str(work), classic_dir=str(CLASSIC))
check("all classic patches applied on the first run", all(s == "applied" for _, _, s in classic_rep) and len(classic_rep) == 20, (len(classic_rep), {s for _, _, s in classic_rep}))
check("all fast patches applied on the first run (29 sites in 5 files)", all(s == "applied" for _, _, s in fast_rep) and len(fast_rep) == 29, (len(fast_rep), {s for _, _, s in fast_rep}))
classic_rep2, fast_rep2 = pf.apply(str(work), classic_dir=str(CLASSIC))
check("a second run changes nothing", all(s == "already applied" for _, _, s in classic_rep2 + fast_rep2))
classic_rep3, fast_rep3 = pf.apply(str(work), check_only=True, classic_dir=str(CLASSIC))
check("check mode reports everything as applied", all(s == "already applied" for _, _, s in classic_rep3 + fast_rep3))
ok = True
for rel in pf.PATCHES:
    try:
        py_compile.compile(str(work / rel), doraise=True)
    except py_compile.PyCompileError as e:
        ok = False
        print(e)
check("every file changed by the fast patches compiles", ok)
marker_counts = {rel: (work / rel).read_text(encoding="utf-8").count(pf.MARK) for rel in pf.PATCHES}
check("every fast patch site carries the marker", all(c >= 1 for c in marker_counts.values()) and sum(marker_counts.values()) >= 22, marker_counts)
fresh = Path(tempfile.mkdtemp(prefix="verl_fast_fresh_"))
for d in ("verl", "agent_system"):
    shutil.copytree(Path(CLONE) / d, fresh / d)
applied_fresh = pf.apply_fast(str(fresh))
check("the fast patches do not depend on the classic ones, they also apply to an unpatched tree", all(st == "applied" for _, _, st in applied_fresh) and len(applied_fresh) == 29, len(applied_fresh))

# ------------------------------------------------------------------------------------------------------------------------------------------------ helpers to run extracted code
def extract(path, cls_name=None, func_names=()):
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    segs = {}
    for node in ast.walk(tree):
        if cls_name and isinstance(node, ast.ClassDef) and node.name == cls_name:
            segs["__class__"] = ast.get_source_segment(src, node)
        if isinstance(node, ast.FunctionDef) and node.name in func_names:
            segs.setdefault(node.name, ast.get_source_segment(src, node))
    return segs


def ident_decorator(*a, **k):
    if len(a) == 1 and callable(a[0]) and not k:
        return a[0]
    return lambda f: f


# ------------------------------------------------------------------------------------------------------------------------------------------------ 2 the sharding manager
seg = extract(work / "verl/workers/sharding_manager/fsdp_vllm.py", "FSDPVLLMShardingManager")["__class__"]


class DTensor:
    pass


class PeftModel:
    pass


class Base:
    pass


log = []


class FakeEngine:
    def wake_up(self, tags=None):
        log.append(("wake_up", tuple(tags) if tags else None))

    def sleep(self, level=1):
        log.append(("sleep", level))


class FakeModel:
    def load_weights(self, named):
        got = list(named)
        log.append(("load_weights", len(got), got))
        return {n for n, _ in got}


class Dev:
    def empty_cache(self):
        log.append(("empty_cache",))

    def current_device(self):
        return "cpu"

    def get_rng_state(self):
        return "rng"

    def set_rng_state(self, s):
        pass


ns = {"torch": torch, "BaseShardingManager": Base, "check_cuda_is_available": ident_decorator, "GPUMemoryLogger": ident_decorator, "PeftModel": PeftModel, "DTensor": DTensor,
      "get_torch_device": lambda: Dev(), "log_gpu_memory_usage": lambda *a, **k: None, "vllm_version": "0.11.0", "inspect": __import__("inspect"), "time": __import__("time"),
      "OrderedDict": __import__("collections").OrderedDict, "List": typing.List, "_qh": qh, "patch_vllm_moe_model_weight_loader": lambda m: None,
      "asdict": lambda x: x, "logger": types.SimpleNamespace(info=lambda *a, **k: None), "FSDP": object, "fsdp_version": lambda m: 0, "load_fsdp_model_to_gpu": lambda m: None,
      "offload_fsdp_model_to_cpu": lambda m: None, "DataProto": object, "all_gather_data_proto": None, "vllm_ps": None, "TensorLoRARequest": None, "LLM": object, "DeviceMesh": object}
exec(seg, ns)
SM = ns["FSDPVLLMShardingManager"]


def make_sm():
    sm = object.__new__(SM)
    state = {"transformer.h.0.attn.c_attn.weight": torch.randn(96, 288), "transformer.h.0.attn.c_attn.bias": torch.randn(288), "transformer.wte.weight": torch.randn(200, 96)}
    sm.module = types.SimpleNamespace(state_dict=lambda: dict(state), _fsdp_wrapped_module=types.SimpleNamespace(), train=lambda: log.append(("train",)))
    sm.inference_engine = FakeEngine()
    sm.model_runner = types.SimpleNamespace(model=FakeModel())
    sm.model_config, sm.device_mesh, sm.offload_param, sm.load_format, sm.layered_summon, sm.full_params = None, None, False, "dummy_hf", True, False
    sm.base_sync_done = False
    sm.policy_version, sm.sample_mode = 0, "train"
    sm.state = state
    return sm


def kinds():
    return [e[0] for e in log]


qh.reload_settings({"FASTRL": "1"})
sm = make_sm()
log.clear()
sm.__enter__()
sm.__exit__(None, None, None)
check("first generation call, the engine wakes (weights), copies all weights, wakes (kv cache), and does not sleep", [k for k in kinds() if k != "empty_cache"] == ["wake_up", "load_weights", "wake_up", "train"] and [e for e in log if e[0] == "load_weights"][0][1] == 3, [e[:2] for e in log])
log.clear()
for _ in range(5):
    sm.__enter__()
    sm.__exit__(None, None, None)
check("five more calls with the same policy version do no wake up, no copy and no sleep", all(k in ("train",) for k in kinds()), kinds())
log.clear()
sm.release()
check("release() sleeps the engine once", [e[0] for e in log if e[0] != "empty_cache"] == ["sleep", "train"], kinds())
log.clear()
sm.release()
check("a second release() does nothing", kinds() == [])
log.clear()
sm.__enter__()
sm.__exit__(None, None, None)
check("after the sleep the next call copies the weights again", "load_weights" in kinds() and "sleep" not in kinds())
log.clear()
sm.policy_version += 1
sm.__enter__()
sm.__exit__(None, None, None)
check("after a new policy version the weights are copied again", "load_weights" in kinds())
log.clear()
sm.sample_mode = "val"
sm.__enter__()
check("with QSAMPLER off, validation uses the same weights and copies nothing", "load_weights" not in kinds(), kinds())
sm.__exit__(None, None, None)
# the noise
qh.reload_settings({"FASTRL": "1", "QSAMPLER": "int4g64", "QSAMPLER_SEED": "3"})
sm = make_sm()
log.clear()
sm.__enter__()
sm.__exit__(None, None, None)
loaded = dict(log[[e[0] for e in log].index("load_weights")][2])
check("QSAMPLER=int4g64, the block weight that vLLM gets is quantized, the bias and the table are the learner's", not torch.equal(loaded["transformer.h.0.attn.c_attn.weight"], sm.state["transformer.h.0.attn.c_attn.weight"])
      and torch.equal(loaded["transformer.h.0.attn.c_attn.bias"], sm.state["transformer.h.0.attn.c_attn.bias"]) and torch.equal(loaded["transformer.wte.weight"], sm.state["transformer.wte.weight"]))
sm.release()
log.clear()
sm.sample_mode = "val"
sm.__enter__()
loaded = dict(log[[e[0] for e in log].index("load_weights")][2])
check("a clean validation copies the exact learner weights", torch.equal(loaded["transformer.h.0.attn.c_attn.weight"], sm.state["transformer.h.0.attn.c_attn.weight"]))
sm.__exit__(None, None, None)
log.clear()
sm.sample_mode = "train"
sm.__enter__()
check("going from a clean validation back to the noisy sampler copies the weights again", "load_weights" in kinds(), kinds())
sm.__exit__(None, None, None)
# the classic behavior with the switches off
qh.reload_settings({})
sm = make_sm()
log.clear()
for _ in range(2):
    sm.__enter__()
    sm.__exit__(None, None, None)
check("with every switch off the manager syncs and sleeps on every call, as the classic runner does", kinds().count("load_weights") == 2 and kinds().count("sleep") == 2, kinds())

# ------------------------------------------------------------------------------------------------------------------------------------------------ 3 the worker
wseg = extract(work / "verl/workers/fsdp_workers.py", "ActorRolloutRefWorker")["__class__"]
tree = ast.parse(wseg)
cls = tree.body[0]
wanted = {"generate_sequences", "rollout_release", "update_actor", "load_checkpoint"}
mseg = {}
src_lines = wseg
for node in cls.body:
    if isinstance(node, ast.FunctionDef) and node.name in wanted:
        mseg[node.name] = ast.get_source_segment(wseg, node)

allseg = {n.name: ast.get_source_segment(wseg, n) for n in cls.body if isinstance(n, ast.FunctionDef)}      # every method, for the text checks

class FakeDispatch:
    DP_COMPUTE_PROTO = "dp"
    ONE_TO_ALL = "all"


class FakeDP:
    def __init__(self):
        self.meta_info = {}

    def to(self, d):
        return self

    @property
    def batch(self):
        return {}


class Timer:
    def __init__(self, **k):
        self.last = 1.0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


wns = {"torch": torch, "register": lambda **k: (lambda f: f), "Dispatch": FakeDispatch, "get_torch_device": lambda: Dev(), "DataProto": FakeDP, "log_gpu_memory_usage": lambda *a, **k: None,
       "logger": types.SimpleNamespace(), "_qh": qh, "psutil": types.SimpleNamespace(virtual_memory=lambda: types.SimpleNamespace(used=0)), "Timer": Timer,
       "load_fsdp_model_to_gpu": lambda m: None, "offload_fsdp_model_to_cpu": lambda m: None, "load_fsdp_optimizer": lambda **k: None, "offload_fsdp_optimizer": lambda **k: None}
exec("class W:\n" + "\n".join("    " + m for m in mseg.values()), wns)
W = wns["W"]
w = object.__new__(W)


class FakeSM:
    def __init__(self):
        self.policy_version, self.sample_mode, self.entered, self.released = 0, "train", [], 0

    def __enter__(self):
        self.entered.append(self.sample_mode)

    def __exit__(self, *a):
        return False

    def preprocess_data(self, p):
        return p

    def postprocess_data(self, o):
        return o

    def release(self):
        self.released += 1


class Out:
    def __init__(self):
        self.meta_info = {}

    def to(self, d):
        return self


w.rollout_sharding_manager = FakeSM()
w._is_rollout = True
w.generation_config = None
w.tokenizer = types.SimpleNamespace(eos_token_id=1, pad_token_id=0)
w.rollout = types.SimpleNamespace(generate_sequences=lambda prompts: Out())
p1 = FakeDP()
p1.meta_info = {"validate": True}
qh.reload_settings({"FASTRL": "1"})
log.clear()
w.generate_sequences(p1)
p2 = FakeDP()
w.generate_sequences(p2)
check("generate_sequences tells the manager if the call is a validation call", w.rollout_sharding_manager.entered == ["val", "train"], w.rollout_sharding_manager.entered)
check("in fast mode generate_sequences does not clear the CUDA cache", "empty_cache" not in kinds(), kinds())
qh.reload_settings({})
log.clear()
w.generate_sequences(FakeDP())
check("with the switches off it clears the cache as the classic code does", "empty_cache" in kinds())
check("rollout_release calls release of the manager", w.rollout_release() is True and w.rollout_sharding_manager.released == 1)
w.rollout_sharding_manager.policy_version = 0
qh.note_policy_update(w)
check("note_policy_update counts a version on the worker", w.rollout_sharding_manager.policy_version == 1)
check("the patched worker source calls note_policy_update in update_actor and load_checkpoint", "_qh.note_policy_update(self)" in mseg["update_actor"] and "_qh.note_policy_update(self, local_path)" in mseg["load_checkpoint"])
check("the three learner temperature sites are patched (old log-prob data and result, reference pass)", allseg["compute_log_prob"].count("_qh.learner_temperature(self.config.rollout.temperature)") == 2 and allseg["compute_ref_log_prob"].count("_qh.learner_temperature(self.config.rollout.temperature)") == 1
      and "self.config.rollout.temperature)" not in allseg["compute_log_prob"].replace("_qh.learner_temperature(self.config.rollout.temperature)", ""))
qh.note_policy_update(w, "/ckpt/run/global_step_20/actor")
check("after a checkpoint load the version is global_step + 1", w.rollout_sharding_manager.policy_version == 21)

# ------------------------------------------------------------------------------------------------------------------------------------------------ 4 the learner forward pass
from transformers import GPT2LMHeadModel  # noqa: E402

aseg = extract(work / "verl/workers/actor/dp_actor.py", None, ("_forward_micro_batch",))["_forward_micro_batch"]


def logprobs_from_logits(logits, labels):
    return torch.gather(F.log_softmax(logits.float(), dim=-1), -1, labels.unsqueeze(-1)).squeeze(-1)


def entropy_from_logits(logits):
    p = torch.softmax(logits.float(), -1)
    return torch.logsumexp(logits.float(), -1) - (p * logits.float()).sum(-1)


ans = {"torch": torch, "verl_F": types.SimpleNamespace(entropy_from_logits=entropy_from_logits), "logprobs_from_logits": logprobs_from_logits, "_qh": qh, "Optional": typing.Optional, "Tuple": typing.Tuple, "List": typing.List, "Dict": typing.Dict, "Union": typing.Union, "Any": typing.Any,
       "index_first_axis": None, "pad_input": None, "rearrange": None, "unpad_input": None, "ulysses_pad": None, "ulysses_pad_and_slice_inputs": None, "gather_outpus_and_unpad": None}
exec("class A:\n    " + aseg, ans)
A = ans["A"]
model = GPT2LMHeadModel.from_pretrained(str(MODEL_DIR)).eval() if (MODEL_DIR / "config.json").exists() else GPT2LMHeadModel(__import__("transformers").GPT2Config(n_layer=2, n_head=3, n_embd=96, vocab_size=1000)).eval()
V = model.config.vocab_size
torch.manual_seed(0)
Bsz, Pl, Rl = 5, 30, 12
prompt = torch.randint(0, V, (Bsz, Pl))
resp = torch.randint(0, V, (Bsz, Rl))
mask = torch.ones(Bsz, Pl + Rl, dtype=torch.long)
mask[0, :7] = 0
mask[2, :3] = 0
mask[1, Pl + 8:] = 0
micro = {"input_ids": torch.cat([prompt, resp], 1), "attention_mask": mask, "position_ids": torch.clip(torch.cumsum(mask, -1) - 1, min=0), "responses": resp}


def run(env):
    qh.reload_settings(env)
    actor = A()
    actor.actor_module, actor.use_remove_padding, actor.use_fused_kernels, actor.device_name, actor.use_ulysses_sp = model, False, False, "cpu", False
    qh.install_sliced_head(model)
    with torch.no_grad():
        return actor._forward_micro_batch(micro_batch=micro, temperature=1.3, calculate_entropy=True)


model_plain = GPT2LMHeadModel.from_pretrained(str(MODEL_DIR)).eval() if (MODEL_DIR / "config.json").exists() else model
ent0, lp0 = run({})
ent1, lp1 = run({"FASTRL": "1"})
check("the patched forward pass with the sliced head gives the same log-probabilities and entropies as without it", torch.allclose(lp0, lp1, atol=1e-5) and torch.allclose(ent0, ent1, atol=1e-5), (float((lp0 - lp1).abs().max()), float((ent0 - ent1).abs().max())))
check("the shapes are (batch, response length)", tuple(lp1.shape) == (Bsz, Rl) and tuple(ent1.shape) == (Bsz, Rl))
check("the key set of the keep variable is reset after the call", qh.KEEP["n"] is None)
qh.reload_settings({})

shutil.rmtree(work, ignore_errors=True)
shutil.rmtree(fresh, ignore_errors=True)
print()
print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
