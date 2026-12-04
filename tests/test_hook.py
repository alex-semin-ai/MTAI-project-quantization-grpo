"""Tests of qsampler_hook.py (the glue of the fast runner). They need no verl-agent, no ray, no vLLM and no GPU.
Run  python tests/test_hook.py [--verl-clone DIR]   with the project Python. DIR is an unpatched checkout of the pinned verl-agent commit (folders verl and agent_system),
it is needed for the check that the batched tokenization gives the same rows as the classic code, that check is skipped with a message when no clone is given.
The model for the sliced head test is the 5M start model, found by default in ../artifacts/models/gpt2_5m_start (HERE/../../artifacts/...)."""
import ast
import json
import os
import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import qsampler_hook as qh  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else "   " + str(detail)))
    if not ok:
        FAILED.append(name)


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


MODEL_DIR = Path(arg("--model", str(ROOT.parent / "artifacts" / "models" / "gpt2_5m_start")))
CLONE = arg("--verl-clone")

# --------------------------------------------------------------------------------------------------------------------------------------------- settings and the gate
s = qh.reload_settings({})
check("without environment variables every switch is off", not (s.fast or s.keep_awake or s.sliced_head or s.skip_empty_cache or s.batch_tokenize or s.tis) and s.qname == "off")
s = qh.reload_settings({"FASTRL": "1"})
check("FASTRL=1 turns on the four speed switches", s.fast and s.keep_awake and s.sliced_head and s.skip_empty_cache and s.batch_tokenize and not s.tis)
s = qh.reload_settings({"FASTRL": "1", "FAST_SLICED_HEAD": "0", "QSAMPLER_TIS": "1", "QSAMPLER_TIS_C": "3"})
check("a switch set by hand wins over FASTRL, TIS and its bound are read", s.keep_awake and not s.sliced_head and s.tis and s.tis_c == 3.0)

qh.reload_settings({"FASTRL": "1"})
sm = types.SimpleNamespace(policy_version=0, sample_mode="train")
check("a fresh gate never skips", not qh.can_skip_sync(sm))
qh.mark_synced(sm)
check("after a sync the same version is skipped", qh.can_skip_sync(sm) and qh.gate.n_skip == 1)
check("keep_awake_exit is True while the engine is awake", qh.keep_awake_exit(sm))
sm.policy_version = 1
check("a new policy version is not skipped", not qh.can_skip_sync(sm))
qh.mark_synced(sm)
qh.gate.mark_asleep()
check("after the sleep the same version is not skipped (the weights must come back)", not qh.can_skip_sync(sm) and not qh.keep_awake_exit(sm))
worker = types.SimpleNamespace(rollout_sharding_manager=types.SimpleNamespace(policy_version=4))
qh.note_policy_update(worker)
qh.reload_settings({})
check("learner temperature is the rollout temperature by default", qh.learner_temperature(1.7) == 1.7)
qh.reload_settings({"QSAMPLER_LEARNER_T": "exact"})
check("QSAMPLER_LEARNER_T=exact gives the learner temperature 1", qh.learner_temperature(1.7) == 1.0)
qh.reload_settings({})
check("note_policy_update counts a version", worker.rollout_sharding_manager.policy_version == 5)
qh.note_policy_update(types.SimpleNamespace())
check("note_policy_update works for a worker without a sharding manager", True)
calls = []
qh.reload_settings({"FASTRL": "1"})
qh.release_rollout(types.SimpleNamespace(rollout_release=lambda: calls.append(1)))
qh.reload_settings({})
qh.release_rollout(types.SimpleNamespace(rollout_release=lambda: calls.append(2)))
check("release_rollout calls the workers only in fast mode", calls == [1])

# --------------------------------------------------------------------------------------------------------------------------------------------- the sampler noise on the way into vLLM
try:
    import quant_sampler as qs
    HAVE_QS = True
except ImportError as e:
    HAVE_QS = False
    print("SKIP the sampler tests, quant_sampler.py is missing", e)
if HAVE_QS:
    torch.manual_seed(0)
    named = [("transformer.h.0.attn.c_attn.weight", torch.randn(96, 288)), ("transformer.h.0.attn.c_attn.bias", torch.randn(288)), ("transformer.wte.weight", torch.randn(300, 96))]
    qh.reload_settings({})
    it = qh.wrap_params(iter(named), 3, "train")
    check("QSAMPLER off, the stream is the very same object", it is not None and [id(t) for _, t in it] == [id(t) for _, t in named])
    with tempfile.TemporaryDirectory() as d:
        logf = os.path.join(d, "q.jsonl")
        qh.reload_settings({"QSAMPLER": "int4g64", "QSAMPLER_SEED": "7", "QSAMPLER_LOG": logf})
        out = list(qh.wrap_params(iter(named), 3, "train"))
        names_same = [n for n, _ in out] == [n for n, _ in named]
        w_changed = not torch.equal(out[0][1], named[0][1])
        bias_same = out[1][1] is named[1][1] or torch.equal(out[1][1], named[1][1])
        wte_same = torch.equal(out[2][1], named[2][1])
        check("int4g64 changes the block weights, not the bias, not the token table", names_same and w_changed and bias_same and wte_same)
        check("the weight copy is logged as one JSON line", os.path.exists(logf) and any(json.loads(l).get("event") == "weight_copy" for l in open(logf)), open(logf).read()[:200] if os.path.exists(logf) else "no file")
        check("validation is clean by default (the weights are the same objects)", [id(t) for _, t in qh.wrap_params(iter(named), 3, "val")] == [id(t) for _, t in named])
        qh.reload_settings({"QSAMPLER": "int4g64", "QSAMPLER_SEED": "7", "QSAMPLER_VALIDATE": "noisy"})
        check("QSAMPLER_VALIDATE=noisy quantizes in validation too", not torch.equal(list(qh.wrap_params(iter(named), 3, "val"))[0][1], named[0][1]))
        qh.reload_settings({"QSAMPLER": "gauss_int4g64", "QSAMPLER_SEED": "7"})
        a = list(qh.wrap_params(iter(named), 3, "train"))[0][1]
        b = list(qh.wrap_params(iter(named), 3, "train"))[0][1]
        c = list(qh.wrap_params(iter(named), 4, "train"))[0][1]
        check("Gaussian noise is the same for the same version and different for the next version", torch.equal(a, b) and not torch.equal(a, c))
        qh.reload_settings({"QSAMPLER": "temp"})
        check("QSAMPLER=temp changes no weight", qh.weights_key("train") == "clean")
        # the noise schedule. strong noise first, a weaker case later, no noise at the end
        qh.reload_settings({"QSAMPLER": "sched:int4g64@0,int8@2,off@4", "QSAMPLER_SEED": "7"})
        key = {v: qh.weights_key("train", v) for v in (0, 1, 2, 3, 4, 9)}
        check("schedule. the weights are noisy before version 4 and clean from version 4", key == {0: "q", 1: "q", 2: "q", 3: "q", 4: "clean", 9: "clean"}, key)
        w = {v: list(qh.wrap_params(iter(named), v, "train"))[0][1] for v in (0, 2, 4)}
        e4, e8 = float((w[0] - named[0][1]).abs().max()), float((w[2] - named[0][1]).abs().max())
        check("schedule. version 0 uses int4g64 (larger error), version 2 uses int8 (smaller error), version 4 passes the very same tensors", e4 > 5 * e8 > 0 and list(qh.wrap_params(iter(named), 4, "train"))[0][1] is named[0][1], (e4, e8))
        check("schedule. is_quantizing is True for the schedule as a whole and False at the end", qh.is_quantizing() and qh.is_quantizing(5) is False and qh.is_quantizing(1))
        qh.reload_settings({"QSAMPLER": "sched:int4g64@0,off@3"})
        gate_ok = []
        for v in (2, 3):
            sm = types.SimpleNamespace(policy_version=v, sample_mode="train")
            gate_ok.append(qh.weights_key(sm.sample_mode, sm.policy_version))
        check("schedule. the sync gate key follows the version (q then clean)", gate_ok == ["q", "clean"], gate_ok)
        for bad in ("sched:int4g64@3", "sched:int4g64@0,off@0", "sched:int4g64", "sched:nonsense@0"):
            try:
                qs.config_from_env({"QSAMPLER": bad})
                check(f"a wrong schedule {bad!r} is refused", False)
            except ValueError:
                check(f"a wrong schedule {bad!r} is refused", True)
qh.reload_settings({})

# --------------------------------------------------------------------------------------------------------------------------------------------- the sliced head
from transformers import GPT2LMHeadModel  # noqa: E402

model = GPT2LMHeadModel.from_pretrained(str(MODEL_DIR)).eval() if (MODEL_DIR / "config.json").exists() else GPT2LMHeadModel(__import__("transformers").GPT2Config(n_layer=2, n_head=3, n_embd=96, vocab_size=1000)).eval()
V = model.config.vocab_size
ids = torch.randint(0, V, (4, 40))
qh.reload_settings({"FASTRL": "1"})
n_swapped = qh.install_sliced_head(model)
check("install_sliced_head swaps the one lm_head and keeps it tied to the token table", n_swapped == 1 and model.lm_head.weight is model.transformer.wte.weight, n_swapped)
with torch.no_grad():
    qh.set_keep(None)
    full = model(input_ids=ids).logits
    qh.set_keep(9)
    part = model(input_ids=ids).logits
    qh.set_keep(None)
check("with keep=9 the logits have 9 positions and equal the last 9 positions of the full logits", part.shape[1] == 9 and torch.equal(part, full[:, -9:]), (part.shape, full.shape))
with torch.no_grad():
    qh.set_keep(100)
    big = model(input_ids=ids).logits
    qh.set_keep(None)
check("a keep larger than the sequence changes nothing", torch.equal(big, full))
R = 5
model.train()
qh.set_keep(R + 1)
loss1 = F.cross_entropy(model(input_ids=ids).logits[:, -R - 1:-1].reshape(-1, V), ids[:, -R:].reshape(-1))
model.zero_grad()
loss1.backward()
g1 = model.transformer.wte.weight.grad.clone()
qh.set_keep(None)
model.zero_grad()
loss2 = F.cross_entropy(model(input_ids=ids).logits[:, -R - 1:-1].reshape(-1, V), ids[:, -R:].reshape(-1))
loss2.backward()
g2 = model.transformer.wte.weight.grad.clone()
check("the loss and the gradient on the answer positions are the same with and without the slice", torch.allclose(loss1, loss2, atol=1e-6) and torch.allclose(g1, g2, atol=1e-5), (float(loss1), float(loss2), float((g1 - g2).abs().max())))
qh.reload_settings({})
m2 = GPT2LMHeadModel(model.config)
check("with the switch off install_sliced_head does nothing", qh.install_sliced_head(m2) == 0)

# --------------------------------------------------------------------------------------------------------------------------------------------- sampler against learner, TIS
torch.manual_seed(1)
B, Rr = 6, 8
resp = torch.randint(0, 100, (B, Rr))
am = torch.cat([torch.ones(B, 10, dtype=torch.long), torch.cat([torch.ones(B, 5, dtype=torch.long), torch.zeros(B, 3, dtype=torch.long)], 1)], 1)
rollout_lp = -torch.rand(B, Rr)
actor_lp = rollout_lp + 0.3 * torch.randn(B, Rr)
rollout_lp = torch.where(am[:, -Rr:].bool(), rollout_lp, torch.full_like(rollout_lp, -1.0))


class FakeBatch:
    def __init__(self, d):
        self.batch = d


fb = FakeBatch({"old_log_probs": actor_lp, "rollout_log_probs": rollout_lp, "responses": resp, "attention_mask": am})
metrics = {}
with tempfile.TemporaryDirectory() as d:
    qh.reload_settings({"QSAMPLER_LOGRHO_FILE": os.path.join(d, "h.jsonl"), "QSAMPLER_TIS": "1", "QSAMPLER_TIS_C": "1.5"})
    qh.after_old_log_prob(fb, metrics, 7, None)
    mask = am[:, -Rr:].bool()
    v = (actor_lp - rollout_lp)[mask]
    check("mean log rho is computed on the response tokens only", abs(metrics["qsampler/logrho_mean"] - float(v.mean())) < 1e-6)
    rho = torch.exp(v)
    check("the k3 estimate of KL(sampler, learner) matches the formula", abs(metrics["qsampler/kl_sampler_learner_k3"] - float(((rho - 1) - v).mean())) < 1e-5)
    line = json.loads(open(os.path.join(d, "h.jsonl")).read().splitlines()[0])
    check("the histogram line has the counts of all tokens", line["step"] == 7 and sum(line["counts"]) + line["below"] + line["above"] == int(mask.sum()) and line["n"] == int(mask.sum()))
    w = fb.batch["tis_weights"]
    check("TIS weights are min(rho, C) on response tokens and 1 elsewhere", torch.allclose(w[mask], torch.exp(v).clamp(max=1.5)) and bool((w[~mask] == 1).all()) and w.shape == actor_lp.shape)
    qh.reload_settings({"QSAMPLER_LOGRHO_FILE": os.path.join(d, "h2.jsonl")})
    fb2 = FakeBatch({"old_log_probs": actor_lp, "rollout_log_probs": rollout_lp, "responses": resp, "attention_mask": am})
    m2_ = {}
    qh.after_old_log_prob(fb2, m2_, 1, None)
    check("TIS off, no weights are stored but the metrics are", "tis_weights" not in fb2.batch and "qsampler/logrho_mean" in m2_)
    qh.reload_settings({})
    fb2b = FakeBatch({"old_log_probs": actor_lp, "rollout_log_probs": rollout_lp, "responses": resp, "attention_mask": am})
    m2b = {}
    qh.after_old_log_prob(fb2b, m2b, 1, None)
    check("with every switch off the function adds nothing (classic behavior)", m2b == {} and "tis_weights" not in fb2b.batch)
    qh.reload_settings({"QSAMPLER_TIS": "1", "QSAMPLER_TIS_C": "1.5"})
    bad_lp = rollout_lp.clone()
    idx = mask.nonzero()[0]
    bad_lp[idx[0], idx[1]] = float("nan")
    fb4 = FakeBatch({"old_log_probs": actor_lp, "rollout_log_probs": bad_lp, "responses": resp, "attention_mask": am})
    m4 = {}
    qh.after_old_log_prob(fb4, m4, 1, None)
    w4 = fb4.batch["tis_weights"]
    check("a NaN sampler log-probability gives weight 1 and finite metrics, and is counted", bool(torch.isfinite(w4).all()) and float(w4[idx[0], idx[1]]) == 1.0 and m4["qsampler/n_nonfinite_tokens"] == 1.0 and m4["qsampler/logrho_mean"] == m4["qsampler/logrho_mean"])
    fb3 = FakeBatch({"old_log_probs": actor_lp, "responses": resp, "attention_mask": am})
    m3 = {}
    qh.after_old_log_prob(fb3, m3, 1, None)
    check("a batch without rollout_log_probs is left alone", m3 == {})

# --------------------------------------------------------------------------------------------------------------------------------------------- the archive of validation rows
try:
    import archive_io
    HAVE_AR = True
except ImportError:
    HAVE_AR = False
    print("SKIP the archive test, archive_io.py is missing")
if HAVE_AR:
    with tempfile.TemporaryDirectory() as d:
        qh.reload_settings({"QSAMPLER_ARCHIVE_DIR": d})
        tok = types.SimpleNamespace(eos_token_id=50256, pad_token_id=50256)
        loop = types.SimpleNamespace(tokenizer=tok, config=types.SimpleNamespace(data=types.SimpleNamespace(max_response_length=6)))
        qh.mark_loop(loop, False)
        P = 5
        prompts = torch.tensor([[50256, 50256, 11, 12, 13], [50256, 21, 22, 23, 24], [50256, 50256, 50256, 31, 32]])
        responses = torch.tensor([[5, 6, 50256, 50256, 50256, 50256], [7, 8, 9, 10, 11, 12], [50256, 50256, 50256, 50256, 50256, 50256]])
        am_p = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 0, 0, 1, 1]])
        am_r = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0]])
        lp = torch.tensor([[-0.1, -0.2, -0.3, -1, -1, -1], [-1.0, -1.1, -1.2, -1.3, -1.4, -1.5], [-0.5, -1, -1, -1, -1, -1]])
        batch = FakeBatch({"prompts": prompts, "responses": responses, "attention_mask": torch.cat([am_p, am_r], 1), "rollout_log_probs": lp})
        qh.archive_step(loop, batch, np.array([True, True, False]), 0)
        qh.archive_step(loop, batch, np.array([True, False, False]), 1)
        qh.archive_close(loop)
        path = os.path.join(d, "val_archive_001.npz")
        check("the archive file is written", os.path.exists(path))
        a = archive_io.load_archive(path)
        check("the archive has 6 rows, 3 per step", a.n == 6, a.n)
        check("prompt padding is removed", list(a.prompt(0)) == [11, 12, 13] and list(a.prompt(2)) == [31, 32])
        check("the response ends at the first end token, which stays in it", list(a.response(0)) == [5, 6, 50256] and list(a.response(1)) == list(range(7, 13)) and list(a.response(2)) == [50256])
        check("the sampler log-probabilities have the length of the response", len(a.rollout_lp(0)) == 3 and abs(float(a.rollout_lp(0)[1]) + 0.2) < 1e-6)
        check("the active flags and the game and agent of a row are kept", [bool(x) for x in a.active[:3]] == [True, True, False] and a.game(4) == 0 and a.agent(4) == 1)
        qh.mark_loop(loop, True)
        qh.archive_step(loop, batch, np.array([True, True, True]), 2)
        check("a training rollout writes nothing", getattr(loop, "_qh_writer", None) is None)
qh.reload_settings({})

# --------------------------------------------------------------------------------------------------------------------------------------------- batched tokenization against the classic code
if CLONE:
    from transformers import AutoTokenizer

    clone = Path(CLONE)
    import typing
    from transformers import PreTrainedTokenizer
    ns = {"torch": torch, "np": np, "F": F, "defaultdict": defaultdict, "PreTrainedTokenizer": PreTrainedTokenizer, "Dict": typing.Dict, "List": typing.List, "Optional": typing.Optional, "Union": typing.Union, "Tuple": typing.Tuple, "Any": typing.Any}

    def grab(relpath, names):
        tree = ast.parse((clone / relpath).read_text(encoding="utf-8"))
        src = (clone / relpath).read_text(encoding="utf-8")
        got = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in names and node.name not in got:
                got[node.name] = ast.get_source_segment(src, node)
        for n in names:
            exec(got[n], ns)

    grab("verl/utils/torch_functional.py", ["pad_sequence_to_length", "postprocess_data", "tokenize_and_postprocess_data"])
    grab("verl/utils/dataset/rl_dataset.py", ["collate_fn"])
    grab("verl/utils/model.py", ["compute_position_id_with_mask"])
    grab("agent_system/multi_turn_rollout/utils.py", ["torch_to_numpy"])
    ns["verl_F"] = types.SimpleNamespace(tokenize_and_postprocess_data=ns["tokenize_and_postprocess_data"])
    ns["process_image"] = lambda x: x

    class DataProto:
        def __init__(self, batch=None, non_tensor_batch=None, meta_info=None):
            self.batch, self.non_tensor_batch, self.meta_info = batch, non_tensor_batch, meta_info

        @classmethod
        def from_single_dict(cls, data, meta_info=None, auto_padding=False):
            t = {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}
            nt = {k: v for k, v in data.items() if isinstance(v, np.ndarray)}
            assert len(t) + len(nt) == len(data)
            return cls(t, nt, meta_info)

    ns["DataProto"] = DataProto
    src_loop = (clone / "agent_system/multi_turn_rollout/rollout_loop.py").read_text(encoding="utf-8")
    tree = ast.parse(src_loop)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TrajectoryCollector")
    methods = {m.name: ast.get_source_segment(src_loop, m) for m in cls.body if isinstance(m, ast.FunctionDef) and m.name in ("preprocess_single_sample", "preprocess_batch")}
    body = "class Classic:\n" + "\n".join("    " + m for m in methods.values())
    exec(body, ns)
    Classic = ns["Classic"]

    class Cfg(dict):
        def __getattr__(self, k):
            return self[k]

        def get(self, k, d=None):
            return dict.get(self, k, d)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    tok.chat_template = "{{ messages[0]['content'] + '\\n' }}"
    tok.pad_token_id = tok.eos_token_id          # verl-agent does this when a tokenizer has no pad token
    rows = [json.loads(l) for l in open(ROOT.parent / "ptq_homework" / "kaggle_upload" / "data" / "test.jsonl", encoding="utf-8")][:60]
    texts = [r["prompt"] for r in rows[:57]] + ["x " * 3000, "", None]
    for trunc in ("left", "right", "middle"):
        cfg = types.SimpleNamespace(data=Cfg(max_prompt_length=952, truncation=trunc, return_raw_chat=True))
        classic = Classic()
        classic.config, classic.tokenizer, classic.processor = cfg, tok, None
        gen = DataProto(batch={"input_ids": torch.zeros(len(texts), 4, dtype=torch.long)}, non_tensor_batch={"raw_prompt": np.array([[{"content": "", "role": "user"}]] * len(texts), dtype=object), "data_source": np.array(["text"] * len(texts), dtype=object)}, meta_info={"validate": True})
        obs = {"text": list(texts), "image": None, "anchor": None}
        ref = classic.preprocess_batch(gen, obs)
        qh.reload_settings({"FASTRL": "1"})
        fast = qh.fast_preprocess_batch(classic, gen, obs, ns["collate_fn"], DataProto, ns["compute_position_id_with_mask"])
        ok = fast is not None and set(ref.batch) == set(fast.batch) and set(ref.non_tensor_batch) == set(fast.non_tensor_batch)
        for k in ref.batch:
            ok = ok and torch.equal(ref.batch[k], fast.batch[k]) and ref.batch[k].dtype == fast.batch[k].dtype
        for k in ref.non_tensor_batch:
            a, b = ref.non_tensor_batch[k], fast.non_tensor_batch[k]
            ok = ok and a.shape == b.shape and a.dtype == b.dtype and all((x == y) if not isinstance(x, (list, np.ndarray)) else list(x) == list(y) for x, y in zip(a.tolist(), b.tolist()))
        check(f"batched tokenization gives the classic rows, truncation {trunc}, {len(texts)} rows with a very long, an empty and a missing text", ok)
        qh.reload_settings({})
        check("with FAST_BATCH_TOKENIZE off the fast function returns None", qh.fast_preprocess_batch(classic, gen, obs, ns["collate_fn"], DataProto, ns["compute_position_id_with_mask"]) is None)
    qh.reload_settings({"FASTRL": "1"})
    check("images are left to the classic code", qh.fast_preprocess_batch(classic, gen, {"text": list(texts), "image": [1] * len(texts), "anchor": None}, ns["collate_fn"], DataProto, ns["compute_position_id_with_mask"]) is None)
    # speed on 240 rows (the rows of one game step of the real run), informational. The classic number on a busy driver of the real run was 0.72 s per step.
    import time
    texts240 = [r["prompt"] for r in rows] * 4
    texts240 = texts240[:240]
    cfg = types.SimpleNamespace(data=Cfg(max_prompt_length=952, truncation="left", return_raw_chat=True))
    classic = Classic()
    classic.config, classic.tokenizer, classic.processor = cfg, tok, None
    gen = DataProto(batch={"input_ids": torch.zeros(240, 4, dtype=torch.long)}, non_tensor_batch={"raw_prompt": np.array([[{"content": "", "role": "user"}]] * 240, dtype=object), "data_source": np.array(["text"] * 240, dtype=object)}, meta_info={})
    obs = {"text": texts240, "image": None, "anchor": None}
    t0 = time.time()
    for _ in range(5):
        classic.preprocess_batch(gen, obs)
    t_classic = (time.time() - t0) / 5
    qh.reload_settings({"FASTRL": "1"})
    t0 = time.time()
    for _ in range(5):
        qh.fast_preprocess_batch(classic, gen, obs, ns["collate_fn"], DataProto, ns["compute_position_id_with_mask"])
    t_fast = (time.time() - t0) / 5
    print(f"INFO preprocess of 240 rows on this computer. classic {t_classic * 1000:.0f} ms, batched {t_fast * 1000:.0f} ms, {t_classic / max(t_fast, 1e-9):.1f} times faster")
    qh.reload_settings({})
else:
    print("SKIP the tokenization equivalence test, give --verl-clone DIR (an unpatched checkout of the pinned commit)")

print()
print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
