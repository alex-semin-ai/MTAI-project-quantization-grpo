"""Glue between verl-agent and the FAST, quantized-sampler runner (the folder grpo_fast). verl-agent is patched by patch_verl_agent_fast.py so that it calls the functions
of this file. Every function does nothing unless its switch is on, so a patched verl-agent without the environment variables below behaves like the classic runner.

Switches (environment variables, read when this file is imported and again by reload_settings())
  FASTRL=1                 master switch of the fast path. It turns on the next four switches unless they are set by hand.
  FAST_KEEP_AWAKE          vLLM stays awake for a whole rollout, the weights are copied into vLLM once per policy version (not once per game step), and vLLM sleeps once
                           when the rollout ends (rollout_release). The classic runner syncs, wakes, sleeps and empties the cache on every one of the 150 steps.
  FAST_SLICED_HEAD         the output head (50257 x 96 for the 5M model, 88 percent of its weights) is applied to the answer positions only (at most 72 of about 1000).
  FAST_NO_EMPTY_CACHE      no torch.cuda.empty_cache() after every generation call.
  FAST_BATCH_TOKENIZE      one batched tokenizer call per game step instead of two calls per sample.
  QSAMPLER=<name>          the sampler noise, see quant_sampler.py (off, int8, int4g64, int8e, int4g64e, int4g64m, gauss_*, temp). Applied while the weights are copied to vLLM.
  QSAMPLER_SEED=<int>      base seed of the noise. The seed of a copy is derived from it and the policy version (QSAMPLER_PER_UPDATE_SEED=1, default).
  QSAMPLER_VALIDATE=clean|noisy   clean (default) validates with the exact weights, so the validation measures the policy and not the noise.
  QSAMPLER_LEARNER_T=exact the learner uses temperature 1 although vLLM samples at the rollout temperature (default tempered, the classic behavior).
  QSAMPLER_TIS=1           truncated importance sampling. Every response token of the learning step is weighted by min(p_learner / p_sampler, QSAMPLER_TIS_C) (default C 2.0).
  QSAMPLER_LOG=<file>      one JSON line per weight copy (config, tensors changed, error, seconds), written by every GPU process.
  QSAMPLER_ARCHIVE_DIR=<dir>   the validation rollout writes an archive of all rows (prompt tokens, response tokens, sampler log-probabilities), see archive_io.py.
  QSAMPLER_LOGRHO_FILE=<file>  one JSON line per update with the histogram of log rho = log p_learner - log p_sampler over the response tokens, and its moments.
"""
import json
import os
import re
import time

# ------------------------------------------------------------------------------------------------------------------------------------------------------------- settings


def _flag(env, name, default):
    v = env.get(name)
    if v is None or v == "":
        return bool(default)
    return v not in ("0", "false", "False", "no", "")


class Settings:
    def __init__(self, environ=None):
        e = os.environ if environ is None else environ
        self.fast = _flag(e, "FASTRL", False)
        self.keep_awake = _flag(e, "FAST_KEEP_AWAKE", self.fast)
        self.sliced_head = _flag(e, "FAST_SLICED_HEAD", self.fast)
        self.skip_empty_cache = _flag(e, "FAST_NO_EMPTY_CACHE", self.fast)
        self.batch_tokenize = _flag(e, "FAST_BATCH_TOKENIZE", self.fast)
        self.qname = e.get("QSAMPLER", "off") or "off"
        self.seed = int(e.get("QSAMPLER_SEED", "0") or 0)
        self.per_update_seed = _flag(e, "QSAMPLER_PER_UPDATE_SEED", True)
        self.validate = e.get("QSAMPLER_VALIDATE", "clean") or "clean"
        if self.validate not in ("clean", "noisy"):
            raise ValueError("QSAMPLER_VALIDATE must be clean or noisy, got " + self.validate)
        self.tis = _flag(e, "QSAMPLER_TIS", False)
        self.learner_t = (e.get("QSAMPLER_LEARNER_T", "tempered") or "tempered").lower()
        if self.learner_t not in ("tempered", "exact"):
            raise ValueError("QSAMPLER_LEARNER_T must be tempered or exact, got " + self.learner_t)
        # tempered (classic, learner divides logits by the rollout temperature) or exact (learner at temperature 1)
        self.tis_c = float(e.get("QSAMPLER_TIS_C", "2.0") or 2.0)
        self.log_file = e.get("QSAMPLER_LOG", "")
        self.archive_dir = e.get("QSAMPLER_ARCHIVE_DIR", "")
        self.logrho_file = e.get("QSAMPLER_LOGRHO_FILE", "")
        self.environ = dict(e)


S = Settings()


def reload_settings(environ=None):
    """Reads the environment again (used by the tests, and by a notebook that changes a switch between two runs in one process)."""
    global S, _CFG
    S = Settings(environ)
    _CFG = None
    gate.reset()
    return S


def _log(obj):
    if not S.log_file:
        return
    try:
        os.makedirs(os.path.dirname(S.log_file) or ".", exist_ok=True)
        with open(S.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": round(time.time(), 3), "pid": os.getpid(), **obj}) + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- quantized sampler
_CFG = None


def _qs():
    import quant_sampler
    return quant_sampler


def _envcfg():
    global _CFG
    if _CFG is None:
        _CFG = _qs().config_from_env(S.environ)
    return _CFG


def qconfig(version=None):
    """The QConfig of quant_sampler.py chosen by QSAMPLER. With a schedule (QSAMPLER=sched:caseA@0,caseB@8,...) it depends on the policy version, the number of finished updates."""
    return _qs().cfg_at(_envcfg(), version)


def is_quantizing(version=None):
    if version is None and _envcfg().schedule:
        return any(c.kind in ("quant", "gauss") for _, c in _envcfg().schedule)
    return qconfig(version).kind in ("quant", "gauss")


def weights_key(mode, version=None):
    """What the vLLM weights are made of. 'clean' (exact learner weights) or 'q' (the noisy sampler copy). Validation is clean unless QSAMPLER_VALIDATE=noisy."""
    if not is_quantizing(version):
        return "clean"
    if mode == "val" and S.validate == "clean":
        return "clean"
    return "q"


def wrap_params(named_iter, version, mode):
    """Called with the stream of (name, full tensor) pairs that FSDPVLLMShardingManager.update_params gives to vLLM. Returns the stream, changed by the sampler noise when it is on."""
    key = weights_key(mode, version)
    if key == "clean":
        return named_iter
    qs = _qs()
    seed = qs.update_seed(S.seed, version) if S.per_update_seed else S.seed
    rank = os.environ.get("RANK", "0")
    quantizer = qs.WeightQuantizer(qconfig(version), seed=seed, keep8_k=_envcfg().keep8_k, log=lambda d: _log({"event": "weight_copy", "version": version, "mode": mode, "rank": rank, **d}))
    return quantizer.wrap(named_iter, tag=f"v{version}-{mode}")


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- the sync gate
class SyncGate:
    """Decides if the vLLM copy of the weights must be refreshed. The classic runner copies the weights before every game step. The weights only change when the learner
    has made an update, so a copy per policy version is enough. awake is True between a full wake up and rollout_release (the sleep at the end of a rollout)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.synced_key = None
        self.awake = False
        self.n_sync = 0
        self.n_skip = 0

    def can_skip(self, version, key):
        return S.keep_awake and self.awake and self.synced_key == (version, key)

    def mark_synced(self, version, key):
        self.synced_key = (version, key)
        self.awake = bool(S.keep_awake)       # without the switch the sharding manager sleeps in __exit__ as before, so release() has nothing to do
        self.n_sync += 1

    def mark_asleep(self):
        self.awake = False


gate = SyncGate()


def can_skip_sync(sm):
    """Used by FSDPVLLMShardingManager.__enter__. sm is the sharding manager, it carries policy_version and sample_mode."""
    if not S.keep_awake:
        return False
    if gate.can_skip(sm.policy_version, weights_key(sm.sample_mode, sm.policy_version)):
        gate.n_skip += 1
        return True
    return False


def mark_synced(sm):
    gate.mark_synced(sm.policy_version, weights_key(sm.sample_mode, sm.policy_version))
    _log({"event": "sync", "version": sm.policy_version, "mode": sm.sample_mode, "key": weights_key(sm.sample_mode, sm.policy_version), "n_sync": gate.n_sync, "n_skip": gate.n_skip})


def keep_awake_exit(sm):
    """Used by __exit__. True means do not sleep, the engine stays awake until rollout_release."""
    return S.keep_awake and gate.awake


def note_policy_update(worker, local_path=None):
    """Called by the worker after update_actor and after a checkpoint is loaded. The next generation must copy the weights again.
    After a checkpoint load the version jumps to global_step + 1, so the per-version noise seeds of a resumed run do not repeat those of the first run."""
    sm = getattr(worker, "rollout_sharding_manager", None)
    if sm is None or not hasattr(sm, "policy_version"):
        return
    m = re.search(r"global_step_(\d+)", str(local_path or ""))
    if m:
        sm.policy_version = max(sm.policy_version + 1, int(m.group(1)) + 1)
    else:
        sm.policy_version += 1


def learner_temperature(rollout_temperature):
    """The temperature the learner divides its logits by. Classic verl-agent uses the rollout temperature, so a sampler at temperature T is trained as the policy softmax(z / T).
    With QSAMPLER_LEARNER_T=exact the learner keeps the exact policy softmax(z) and the sampler temperature acts as noise, which TIS can correct."""
    return 1.0 if S.learner_t == "exact" else rollout_temperature


def release_rollout(actor_rollout_wg):
    """Called by the trainer when a rollout phase ends (training rollout and validation rollout). The vLLM engine sleeps once, the learner gets its memory."""
    if S.keep_awake:
        actor_rollout_wg.rollout_release()


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- the sliced output head
KEEP = {"n": None}


def set_keep(n):
    KEEP["n"] = n


def _make_sliced_head_class():
    import torch

    class SlicedHead(torch.nn.Linear):
        """nn.Linear that, while KEEP['n'] is set, applies itself to the last n positions of its input only. The learner and the log-probability passes need the logits of the
        answer positions only (at most 72 of about 1000), so the 50257 x 96 head works on 7 percent of the positions."""

        def forward(self, x):
            n = KEEP["n"]
            if n is not None and x.dim() == 3 and x.size(1) > n:
                x = x[:, -n:]
            return super().forward(x)

    return SlicedHead


_SLICED = None
_WARNED = {"no_rollout_lp": False, "no_sliced_head": False, "tis_temp": False}


def install_sliced_head(module):
    """Swaps the class of the language model head (a plain nn.Linear named lm_head) in place. The weights, the tying with the token table and the FSDP wrapping stay as they are."""
    global _SLICED
    if not S.sliced_head or getattr(module, "_qh_sliced_done", False):
        return 0
    import torch
    if _SLICED is None:
        _SLICED = _make_sliced_head_class()
    n = 0
    for name, m in module.named_modules():
        if name.split(".")[-1] == "lm_head" and type(m) is torch.nn.Linear:
            m.__class__ = _SLICED
            n += 1
    if n == 0:
        if not _WARNED["no_sliced_head"]:
            _WARNED["no_sliced_head"] = True
            print("[qsampler] WARNING sliced head requested but no plain nn.Linear named lm_head was found, the full head is computed (slower, same numbers). Set FAST_SLICED_HEAD=0 to silence.")
        return 0
    try:
        module._qh_sliced_done = True      # the next micro-batch does not walk the modules again
    except AttributeError:
        pass
    return n


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- fast prompt preparation
def fast_preprocess_batch(collector, gen_batch, obs, collate_fn, DataProto, compute_position_id_with_mask):
    """The result of TrajectoryCollector.preprocess_batch for text observations, with one batched tokenizer call. Returns None when the case is not handled (images, anchors,
    unknown truncation), then the caller runs the classic code. The rows go through the same collate_fn as in the classic path, so every field has the same type and shape."""
    if not S.batch_tokenize:
        return None
    import numpy as np
    import torch
    texts = obs.get("text", None)
    if texts is None or obs.get("image", None) is not None or obs.get("anchor", None) is not None:
        return None
    cfg = collector.config
    tok = collector.tokenizer
    n = len(gen_batch.batch["input_ids"])
    if len(texts) != n:
        return None
    max_len = int(cfg.data.max_prompt_length)
    truncation = cfg.data.truncation
    if truncation not in ("left", "right", "middle", "error"):
        return None
    kw = cfg.data.get("apply_chat_template_kwargs", {})
    data_source = gen_batch.non_tensor_batch["data_source"]
    return_raw = bool(cfg.data.get("return_raw_chat", False))
    chats, prompts = [], []
    for t in texts:
        content = "" if t is None else t
        chat = [{"content": content, "role": "user"}]
        chats.append(chat)
        prompts.append(tok.apply_chat_template(np.array(chat), add_generation_prompt=True, tokenize=False, **kw))
    enc = tok(prompts, add_special_tokens=False)["input_ids"]
    pad_id = tok.pad_token_id
    if pad_id is None:
        return None
    ids = torch.full((n, max_len), int(pad_id), dtype=torch.long)
    mask = torch.zeros((n, max_len), dtype=torch.long)
    raw_ids = []
    for i, row in enumerate(enc):
        L = len(row)
        if L > max_len:
            if truncation == "error":
                raise NotImplementedError(f"sequence_length={L} is larger than max_length={max_len}")
            if truncation == "left":
                row = row[-max_len:]
            elif truncation == "right":
                row = row[:max_len]
            else:
                left_half = max_len // 2
                row = row[:left_half] + row[-(max_len - left_half):]
        k = len(row)
        ids[i, max_len - k:] = torch.tensor(row, dtype=torch.long)
        mask[i, max_len - k:] = 1
        raw_ids.append(list(row))
    pos = compute_position_id_with_mask(mask)
    rows = []
    for i in range(n):
        d = {"input_ids": ids[i], "attention_mask": mask[i], "position_ids": pos[i], "raw_prompt_ids": raw_ids[i], "anchor_obs": None, "index": i, "data_source": data_source[i]}
        if return_raw:
            d["raw_prompt"] = chats[i]
        rows.append(d)
    return DataProto.from_single_dict(data=collate_fn(rows), meta_info=gen_batch.meta_info)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- validation archive
def mark_loop(loop, is_train):
    loop._qh_is_train = bool(is_train)
    loop._qh_writer = None                 # a validation that was aborted must not leave its writer to the next one


def _eos_cut(row, eos_id):
    """Length of a response row padded with pad tokens. The first end token is part of the response (as in get_response_mask)."""
    for j, t in enumerate(row):
        if t == eos_id:
            return j + 1
    return len(row)


def archive_step(loop, batch, active_masks, step):
    """Called once per game step of a VALIDATION rollout, after the generation. Appends all rows of the step to the archive."""
    if not S.archive_dir or getattr(loop, "_qh_is_train", True):
        return
    import archive_io
    w = getattr(loop, "_qh_writer", None)
    if w is None:
        os.makedirs(S.archive_dir, exist_ok=True)
        loop._qh_seq = getattr(loop, "_qh_seq", 0) + 1
        path = os.path.join(S.archive_dir, f"val_archive_{loop._qh_seq:03d}.npz")
        eos = int(loop.tokenizer.eos_token_id)
        pad = int(loop.tokenizer.pad_token_id if loop.tokenizer.pad_token_id is not None else eos)
        w = archive_io.ArchiveWriter(path, response_len=int(loop.config.data.max_response_length), pad_id=pad, eos_id=eos)
        loop._qh_writer = w
        loop._qh_path = path
    prompts = batch.batch["prompts"].cpu()
    responses = batch.batch["responses"].cpu()
    P = prompts.size(1)
    am = batch.batch["attention_mask"].cpu()[:, :P].bool()
    lp = batch.batch["rollout_log_probs"].cpu() if "rollout_log_probs" in batch.batch.keys() else None
    eos_id = int(loop.tokenizer.eos_token_id)
    p_ids, r_ids, lps = [], [], []
    for i in range(prompts.size(0)):
        p_ids.append(prompts[i][am[i]].tolist())
        row = responses[i].tolist()
        L = _eos_cut(row, eos_id)
        r_ids.append(row[:L])
        lps.append(lp[i][:L].tolist() if lp is not None else None)
    w.add(int(step), list(range(prompts.size(0))), p_ids, r_ids, lps if lp is not None else None, [bool(x) for x in active_masks])


def archive_close(loop):
    w = getattr(loop, "_qh_writer", None)
    if w is None:
        return
    w.close()
    _log({"event": "archive_written", "path": getattr(loop, "_qh_path", "")})
    loop._qh_writer = None


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- sampler against learner
HIST_EDGES = None


def _hist_edges():
    global HIST_EDGES
    if HIST_EDGES is None:
        import numpy as np
        HIST_EDGES = np.linspace(-3.0, 3.0, 121)
    return HIST_EDGES


def log_ratio_stats(actor_lp, rollout_lp, mask, tis_c):
    """Statistics of log rho = log p_learner - log p_sampler of the sampled tokens (tensors on the CPU, mask is a bool tensor, True on response tokens).
    The sampler draws the tokens, so log rho is its own importance ratio. KL(sampler || learner) is estimated by the unbiased k3 estimator mean((rho - 1) - log rho)."""
    import torch
    logr = (actor_lp.float() - rollout_lp.float())
    v = logr[mask]
    if v.numel() == 0:
        return {}, logr
    rho = torch.exp(v.clamp(-20, 20))
    st = {
        "qsampler/n_tokens": float(v.numel()),
        "qsampler/logrho_mean": float(v.mean()),
        "qsampler/logrho_std": float(v.std()) if v.numel() > 1 else 0.0,
        "qsampler/logrho_abs_mean": float(v.abs().mean()),
        "qsampler/logrho_abs_p99": float(torch.quantile(v.abs()[: min(v.numel(), 2_000_000)], 0.99)),
        "qsampler/share_shifted_0.05": float((v.abs() > 0.05).float().mean()),
        "qsampler/kl_sampler_learner_k3": float(((rho - 1.0) - v).mean()),
        "qsampler/rho_max": float(rho.max()),
        "qsampler/share_rho_above_C": float((rho > tis_c).float().mean()),
    }
    return st, logr


def after_old_log_prob(batch, metrics, step, config):
    """Called by the trainer right after the learner has recomputed old_log_probs. Adds the sampler-against-learner metrics, appends the histogram of log rho to the file
    QSAMPLER_LOGRHO_FILE, and with QSAMPLER_TIS=1 stores the per-token importance weights that the policy loss uses."""
    if not (S.fast or S.tis or S.logrho_file or S.qname != "off" or S.learner_t == "exact"):
        return                              # everything off behaves exactly like the classic runner
    keys = batch.batch.keys()
    if "rollout_log_probs" not in keys:
        if not _WARNED["no_rollout_lp"]:
            _WARNED["no_rollout_lp"] = True
            print("[qsampler] the batch has no rollout_log_probs, no sampler statistics and no importance weights")
        return
    import numpy as np
    import torch
    if S.tis and not _WARNED["tis_temp"]:
        try:
            rc = config.actor_rollout_ref.rollout
            if float(rc.temperature) != 1.0 and "processed_logprobs" not in str(rc.get("engine_kwargs", {})):
                _WARNED["tis_temp"] = True
                print("[qsampler] WARNING TIS is on and the rollout temperature is not 1, but logprobs_mode=processed_logprobs is not set, so the sampler log-probabilities are raw and TIS corrects nothing")
        except Exception:
            pass
    actor_lp = batch.batch["old_log_probs"]
    rollout_lp = batch.batch["rollout_log_probs"]
    resp_len = batch.batch["responses"].size(1)
    mask = batch.batch["attention_mask"][:, -resp_len:].bool()
    logr_all = actor_lp.float() - rollout_lp.float()
    ok = mask & torch.isfinite(logr_all)       # a NaN or inf log-probability of the sampler (fp16 overflow under noise) must not reach the loss
    n_bad = int(mask.sum() - ok.sum())
    st, logr = log_ratio_stats(actor_lp, rollout_lp, ok, S.tis_c)
    metrics["qsampler/n_nonfinite_tokens"] = float(n_bad)
    if n_bad:
        print(f"[qsampler] WARNING step {step}, {n_bad} response tokens have a non finite log-probability, their importance weight is set to 1")
    if not st:
        return
    mask = ok
    metrics.update(st)
    if S.logrho_file:
        v = logr[mask].numpy()
        edges = _hist_edges()
        counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
        try:
            os.makedirs(os.path.dirname(S.logrho_file) or ".", exist_ok=True)
            with open(S.logrho_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": int(step), "n": int(v.size), "counts": counts.tolist(), "edges": [float(edges[0]), float(edges[-1]), len(edges) - 1],
                                    "mean": st["qsampler/logrho_mean"], "std": st["qsampler/logrho_std"], "kl_k3": st["qsampler/kl_sampler_learner_k3"],
                                    "below": int((v < edges[0]).sum()), "above": int((v > edges[-1]).sum())}) + "\n")
        except OSError:
            pass
    if S.tis:
        w = torch.exp(logr.clamp(-20, 20)).clamp(max=S.tis_c)
        w = torch.where(mask, w, torch.ones_like(w))
        batch.batch["tis_weights"] = w
        metrics["qsampler/tis_weight_mean"] = float(w[mask].mean())
