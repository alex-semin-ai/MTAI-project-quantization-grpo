"""Fake quantization of the sampler weights for the GRPO experiments. Pure torch, no verl imports.

The learner keeps full precision weights. Before each weight sync to the sampler (vLLM) the weights pass through WeightQuantizer.wrap, which
quantizes and dequantizes the target tensors (values stay float). The quantization math is reused from ptq_lib.py (the PTQ homework):
qrange, calc_qparams, fake_quant and quant_weight. This file adds only what the homework lacks, group-wise scales (groups along the input
dimension, the last group may be ragged), the HF Conv1D layout, Gaussian noise controls, seeds and logging.

Named configs (see NAMED)
  off, int8, int4g64, int8e, int4g64e, int4g64m, gauss_int8, gauss_int4g64, gauss_int8e, gauss_int4g64e, temp
  "e" quantizes the token table too. "m" keeps the K most sensitive block tensors (pilot ranking) at 8 bits. "gauss_*" adds Gaussian noise with
  the same per-tensor RMS error as the matching quant config. "temp" changes no weights (the temperature is set elsewhere).

Environment variables (config_from_env)  QSAMPLER, QSAMPLER_SEED, QSAMPLER_KEEP8_K, QSAMPLER_LOG

Example
  import quant_sampler as qs
  env = qs.config_from_env(os.environ)
  q = qs.WeightQuantizer(env.cfg, seed=env.seed, log=qs.jsonl_logger(env.log_path))
  for name, tensor in q.wrap(model.named_parameters(), tag="step 10"): load(name, tensor)

Self test  python tests/test_quant_sampler.py
"""
import csv
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ptq_lib as pl  # noqa: E402  (unmodified copy of the homework library)

PILOT_W4_CSV = os.path.join(HERE, "pilot", "5m_sensitivity_W4.csv")


@dataclasses.dataclass(frozen=True)
class QConfig:
    name: str = "off"
    kind: str = "off"              # off | quant | gauss | temp
    bits: int = 8                  # 8 or 4
    group: int = 0                 # 0 means one scale per output channel, 64 means groups of 64 along the input dimension
    symmetric: bool = True
    embedding: bool = False        # also quantize the token table (and the tied head)
    match: str = ""                # kind gauss. Name of the quant config whose per-tensor error RMS the noise copies
    keep8: Tuple[str, ...] = ()    # canonical HF tensor names that stay at 8 bits when bits is 4
    scope: str = "all"             # which tensors. all = the block weights (and the token table when embedding is True) | emb = only the token table and the head | mlp = only the MLP weights | attn = only the attention weights
    backend: str = "own"           # own (ptq_lib, this file) | torchao | modelopt | torch (see lib_backends.py)
    spec: str = ""                 # backend specific, for modelopt and torch (for example int4_b64, fp8_2d, fp8_e4m3_pc)


NAMED = {
    "off": QConfig("off", "off"),
    "int8": QConfig("int8", "quant", 8, 0),
    "int4g64": QConfig("int4g64", "quant", 4, 64),
    "int8e": QConfig("int8e", "quant", 8, 0, embedding=True),
    "int4g64e": QConfig("int4g64e", "quant", 4, 64, embedding=True),
    "int4g64m": QConfig("int4g64m", "quant", 4, 64),          # keep8 is filled in by get_config
    "gauss_int8": QConfig("gauss_int8", "gauss", 8, 0, match="int8"),
    "gauss_int4g64": QConfig("gauss_int4g64", "gauss", 4, 64, match="int4g64"),
    "gauss_int8e": QConfig("gauss_int8e", "gauss", 8, 0, embedding=True, match="int8e"),
    "gauss_int4g64e": QConfig("gauss_int4g64e", "gauss", 4, 64, embedding=True, match="int4g64e"),
    "temp": QConfig("temp", "temp"),
}


def _register_lib_cases():
    """Cases that call libraries (lib_backends.py). Each gets a Gaussian control "gauss_<name>" with the same per-tensor error RMS.
    Names. ao = torchao, mo = Model Optimizer, tn = plain torch. pc = one scale per channel, g32 = groups of 32, b64 = blocks of 64, a trailing e = token table too."""
    cases = []
    for bits in (8, 6, 5, 4):
        cases.append((f"ao_int{bits}_pc", "torchao", bits, 0, "", False))
    for bits in (4, 3):
        for g in (128, 64, 32):
            cases.append((f"ao_int{bits}_g{g}", "torchao", bits, g, "", False))
    for g in (128, 32):
        cases.append((f"ao_int2_g{g}", "torchao", 2, g, "", False))
    for name, bits, g in (("ao_int8_pce", 8, 0), ("ao_int6_pce", 6, 0), ("ao_int4_g64e", 4, 64), ("ao_int3_g64e", 3, 64)):
        cases.append((name, "torchao", bits, g, "", True))
    cases += [("mo_int8_pc", "modelopt", 8, 0, "int8", False), ("mo_int4_b64", "modelopt", 4, 64, "int4_b64", False), ("mo_int4_b32", "modelopt", 4, 32, "int4_b32", False),
              ("mo_fp8_2d", "modelopt", 8, 0, "fp8_2d", False),
              ("tn_int8_pc", "torch", 8, 0, "int8_pc", False), ("tn_fp8_e4m3_pc", "torch", 8, 0, "fp8_e4m3_pc", False), ("tn_fp8_e5m2_pc", "torch", 8, 0, "fp8_e5m2_pc", False)]
    scoped = []                                                       # one part of the model only (the token table is where the entropy rises for the smallest change of the argmax)
    for bits in (4, 3, 2):
        scoped.append((f"ao_int{bits}_g32_emb", bits, 32, "emb"))
        scoped.append((f"ao_int{bits}_pc_emb", bits, 0, "emb"))
    for bits in (3, 2):
        scoped.append((f"ao_int{bits}_g32_mlp", bits, 32, "mlp"))
        scoped.append((f"ao_int{bits}_g32_attn", bits, 32, "attn"))
    for name, backend, bits, group, spec, emb in cases:
        NAMED[name] = QConfig(name, "quant", bits, group, embedding=emb, backend=backend, spec=spec)
        NAMED["gauss_" + name] = QConfig("gauss_" + name, "gauss", bits, group, embedding=emb, match=name, backend=backend, spec=spec)
    for name, bits, group, scope in scoped:
        NAMED[name] = QConfig(name, "quant", bits, group, embedding=(scope == "emb"), scope=scope, backend="torchao")
        NAMED["gauss_" + name] = QConfig("gauss_" + name, "gauss", bits, group, embedding=(scope == "emb"), scope=scope, match=name, backend="torchao")


_register_lib_cases()
LIB_CASES = sorted(n for n, c in NAMED.items() if c.backend != "own" and c.kind == "quant")

# ----------------------------------------------------------------------------------------------------------- names
_BLOCK_RE = re.compile(r"(?:^|\.)h\.(\d+)\.(attn\.c_attn|attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.weight$")
_WTE_RE = re.compile(r"(?:^|\.)wte\.weight$")
_HEAD_RE = re.compile(r"(?:^|\.)lm_head\.weight$")
_PILOT_MAP = {"c_attn": "attn.c_attn", "attn_proj": "attn.c_proj", "c_fc": "mlp.c_fc", "mlp_proj": "mlp.c_proj"}


def canonical_name(name):
    """The HF name without any wrapper prefix, or None for a tensor that is never quantized.
    transformer.h.N.attn.c_attn.weight, transformer.wte.weight, lm_head.weight."""
    m = _BLOCK_RE.search(name)
    if m:
        return f"transformer.h.{m.group(1)}.{m.group(2)}.weight"
    if _WTE_RE.search(name):
        return "transformer.wte.weight"
    if _HEAD_RE.search(name):
        return "lm_head.weight"
    return None


def is_embedding_name(canon):
    return canon in ("transformer.wte.weight", "lm_head.weight")


def is_target(name, embedding=False):
    """True for the weights of c_attn, c_proj (attention), c_fc, c_proj (mlp) of every block, and with embedding=True the token table and the head."""
    c = canonical_name(name)
    if c is None:
        return False
    return embedding if is_embedding_name(c) else True


def cfg_targets(name, cfg):
    """True when the tensor `name` is changed by the config. Uses the scope of the config."""
    canon = canonical_name(name)
    if canon is None:
        return False
    if cfg.scope == "emb":
        return is_embedding_name(canon)
    if cfg.scope == "mlp":
        return ".mlp." in canon
    if cfg.scope == "attn":
        return ".attn." in canon
    return is_target(name, cfg.embedding)


def pilot_to_hf(layer):
    """MiniGPT2 name of the homework to the HF name. blocks.N.c_attn gives transformer.h.N.attn.c_attn.weight, wte and lm_head give transformer.wte.weight."""
    if layer in ("wte", "lm_head"):
        return "transformer.wte.weight"
    m = re.match(r"blocks\.(\d+)\.(\w+)$", layer)
    return f"transformer.h.{m.group(1)}.{_PILOT_MAP[m.group(2)]}.weight"


def load_pilot_ranking(csv_path=PILOT_W4_CSV):
    """HF tensor names ordered from most to least sensitive (largest cross-entropy increase under 4 bits), from the homework CSV.
    lm_head and wte are the same tensor in HF, so the name appears once."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: -float(r["d_ce"]))
    out = []
    for r in rows:
        h = pilot_to_hf(r["layer"])
        if h not in out:
            out.append(h)
    return out


def get_config(name, keep8_k=6, pilot_csv=PILOT_W4_CSV):
    """A named QConfig. For int4g64m the K most sensitive BLOCK tensors of the pilot ranking are kept at 8 bits."""
    if name not in NAMED:
        raise ValueError(f"unknown QSAMPLER config {name!r}, choose one of {sorted(NAMED)}")
    cfg = NAMED[name]
    if name == "int4g64m":
        blocks = [n for n in load_pilot_ranking(pilot_csv) if not is_embedding_name(n)]
        cfg = dataclasses.replace(cfg, keep8=tuple(blocks[:int(keep8_k)]))
    return cfg


# ----------------------------------------------------------------------------------------------------------- math
def _quant_2d(x, bits, group, symmetric=True):
    """Fake quantizes x [C, K] with one scale per row (group 0) or per group of `group` columns of a row. x is float32.
    The last group of a row may be shorter (ragged). The row is padded with zeros to a multiple of the group size. This does not change any
    scale, because the symmetric scale is max(|min|, |max|) / qmax and a zero never raises the absolute maximum. A padded zero quantizes to 0 and is cut off.
    Returns (dequantized [C, K], step per element [C, K] as a broadcast view or tensor)."""
    C, K = x.shape
    if group <= 0 or group >= K:
        lo, hi = x.amin(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)
        if group <= 0:
            return pl.quant_weight(x, bits, symmetric, per_channel=True), pl.calc_qparams(lo, hi, bits, symmetric)[0]
        s, z, qmin, qmax = pl.calc_qparams(lo, hi, bits, symmetric)
        return pl.fake_quant(x, s, z, qmin, qmax), s
    G = -(-K // group)
    xp = F.pad(x, (0, G * group - K)).reshape(C, G, group)
    lo, hi = xp.amin(dim=-1, keepdim=True), xp.amax(dim=-1, keepdim=True)
    s, z, qmin, qmax = pl.calc_qparams(lo, hi, bits, symmetric)
    q = pl.fake_quant(xp, s, z, qmin, qmax).reshape(C, G * group)[:, :K]
    step = s.expand(C, G, group).reshape(C, G * group)[:, :K]
    return q, step


def _layout_view(w, canon):
    """(x, back) where x is the weight as [channels, input dim] and back(x) returns the original layout.
    Conv1D weights are [in, out] (channels on dim 1). The token table and the head are [V, d] (channels on dim 0)."""
    if is_embedding_name(canon):
        return w, (lambda y: y)
    return w.t(), (lambda y: y.t().contiguous())


def _bits_group(canon, cfg):
    if cfg.bits == 4 and canon in cfg.keep8:
        return 8, 0
    return cfg.bits, cfg.group


def _quant_stats(w, name, cfg):
    """(quantized tensor in the dtype of w, max error over step, squared error sum, step is float32 [C,K] or None)."""
    canon = canonical_name(name)
    bits, group = _bits_group(canon, cfg)
    x, back = _layout_view(w.detach().float(), canon)
    if cfg.backend != "own":                                        # a library does the rounding, the step of its grid is not known here
        import lib_backends as lb
        q = lb.fake_quant(x.contiguous(), cfg.backend, bits, group, cfg.spec).to(x.device)
        out = back(q).to(w.dtype)
        err = (_layout_view(out.float(), canon)[0] - x).abs()
        return out, float("nan"), float((err.double() ** 2).sum())
    q, step = _quant_2d(x, bits, group, cfg.symmetric)
    out = back(q).to(w.dtype)
    # The error is measured after the cast to the dtype of w. For bf16 or fp16 weights the dequantized grid values are rounded again,
    # so the grid is not kept exactly and the ratio can be a little above 0.5. For float32 weights the ratio is at most 0.5.
    err = (_layout_view(out.float(), canon)[0] - x).abs()
    ratio = float((err / step.expand_as(err)).max())
    return out, ratio, float((err.double() ** 2).sum())


def _tensor_seed(seed, canon):
    key = "transformer.wte.weight" if canon == "lm_head.weight" else canon     # a tied head gets the same noise as the table
    h = hashlib.sha256(f"{int(seed)}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFFFFFFFFFF


def make_generator(seed, name):
    """CPU generator for one tensor. The same (seed, tensor name) gives the same stream in every process."""
    g = torch.Generator(device="cpu")
    g.manual_seed(_tensor_seed(seed, canonical_name(name) or name))
    return g


def _apply(w, name, cfg, generator=None, keep8_k=6, stats=None):
    """Core of quantize_weight. When stats is a dict it receives sq (squared error), n, max_ratio."""
    if cfg.kind in ("off", "temp") or not cfg_targets(name, cfg):
        return w
    if not bool(torch.isfinite(w).all()):
        raise ValueError(f"tensor {name} has NaN or inf values, refusing to quantize it")
    if cfg.kind == "quant":
        out, ratio, sq = _quant_stats(w, name, cfg)
        if stats is not None:
            stats["max_ratio"] = float("nan") if ratio != ratio else max(stats.get("max_ratio", 0.0), ratio)     # nan for a library backend (the step of its grid is not known)
            stats["sq"] = stats.get("sq", 0.0) + sq
    elif cfg.kind == "gauss":
        if generator is None:
            raise ValueError("kind gauss needs a torch.Generator")
        ref = get_config(cfg.match, keep8_k)
        _, _, sq_ref = _quant_stats(w, name, ref)
        rms = (sq_ref / w.numel()) ** 0.5
        noise = torch.randn(w.shape, generator=generator, dtype=torch.float32, device="cpu") * rms
        out = (w.detach().float() + noise.to(w.device)).to(w.dtype)
        if stats is not None:
            stats["sq"] = stats.get("sq", 0.0) + float(((out.float() - w.float()).double() ** 2).sum())
            stats["max_ratio"] = float("nan")
    else:
        raise ValueError(f"unknown kind {cfg.kind}")
    if stats is not None:
        stats["n"] = stats.get("n", 0) + w.numel()
        stats["norm_sq"] = stats.get("norm_sq", 0.0) + float((w.detach().double() ** 2).sum())
        stats["tensors"] = stats.get("tensors", 0) + 1
    return out


def quantize_weight(w, name, cfg, generator=None):
    """Fake quantized (or noisy) copy of w with the same shape and dtype. Non-target names and the kinds off and temp return w itself."""
    return _apply(w, name, cfg, generator)


class WeightQuantizer:
    """Applies a QConfig to a stream of (name, tensor) pairs. wrap() is a generator, so the tensors can arrive one by one."""

    def __init__(self, cfg, seed=0, log=None, keep8_k=6):
        self.cfg, self.seed, self.log, self.keep8_k = cfg, int(seed), log, keep8_k
        self._summary = None

    def wrap(self, named_params_iter, tag="", seed=None):
        cfg, seed = self.cfg, self.seed if seed is None else int(seed)
        st, t0 = {}, time.time()
        tied = {}                                                   # storage of a table or head seen before, so a tied pair is changed and counted once
        with torch.no_grad():
            for name, t in named_params_iter:
                if cfg.kind in ("off", "temp") or not cfg_targets(name, cfg):
                    yield name, t                                   # same object, no copy
                    continue
                # The token table and the head are one tied tensor. They arrive as the same storage, or (gathered from FSDP shards) as two tensors with equal values.
                # Either way the second one gets the result of the first, so the tied pair is changed and counted once. Two tensors with different values are never merged.
                key = ("emb", tuple(t.shape), str(t.dtype)) if is_embedding_name(canonical_name(name)) else None
                if key is not None and key in tied and (tied[key][0] is t or tied[key][0].data_ptr() == t.data_ptr() or torch.equal(tied[key][0], t)):
                    yield name, tied[key][1]
                    continue
                gen = make_generator(seed, name) if cfg.kind == "gauss" else None
                out = _apply(t, name, cfg, gen, self.keep8_k, st)
                if key is not None and key not in tied:
                    tied[key] = (t, out)
                yield name, out
        n = st.get("n", 0)
        self._summary = {
            "tag": tag, "config": cfg.name, "seed": seed,
            "tensors_changed": st.get("tensors", 0), "weights_changed": n,
            "rms_error": (st["sq"] / n) ** 0.5 if n else 0.0,
            "max_err_over_step": (None if st.get("max_ratio", 0.0) != st.get("max_ratio", 0.0) else st.get("max_ratio", 0.0)) if n else 0.0,   # null for gauss
            "rel_error": (st["sq"] / max(st["norm_sq"], 1e-30)) ** 0.5 if n else 0.0,
            "seconds": round(time.time() - t0, 4),
        }
        if cfg.kind in ("quant", "gauss") and n == 0:
            self._summary["error"] = "no tensor was changed, the names of the stream match no target"
            if self.log is not None:
                self.log(dict(self._summary))
            raise RuntimeError(f"WeightQuantizer {cfg.name}. {self._summary['error']}. Check the tensor names, tag {tag!r}")
        if self.log is not None:
            self.log(dict(self._summary))

    def summary(self):
        return self._summary


def fake_quant_state_dict(state, cfg, seed=0, keep8_k=6):
    """A new dict with the target tensors fake quantized and every other tensor passed through (the same objects)."""
    return dict(WeightQuantizer(cfg, seed, keep8_k=keep8_k).wrap(state.items()))


# ----------------------------------------------------------------------------------------------------------- env
EnvConfig = dataclasses.make_dataclass("EnvConfig", ["cfg", "seed", "keep8_k", "log_path", ("schedule", tuple, dataclasses.field(default=()))])


def parse_schedule(text, keep8_k=6):
    """"sched:caseA@0,caseB@8,off@14" gives ((0, QConfig A), (8, QConfig B), (14, QConfig off)). The number is the policy version, the number of finished updates in a run
    without a restart, from which the case is used. After a restart from a checkpoint the version of verl-agent is one higher (note_policy_update in qsampler_hook.py takes the
    larger of version + 1 and global_step + 1), so a switch happens one update earlier in the part of the run after the restart. The first entry must start at 0 and the starts must grow."""
    body = text[len("sched:"):] if text.startswith("sched:") else text
    out = []
    for part in [p.strip() for p in body.split(",") if p.strip()]:
        name, _, start = part.partition("@")
        if not start.strip().isdigit():
            raise ValueError(f"schedule entry {part!r} must look like name@version")
        out.append((int(start), get_config(name.strip(), keep8_k)))
    if not out or out[0][0] != 0:
        raise ValueError("a schedule needs at least one entry and the first must start at 0")
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise ValueError("the versions of a schedule must grow")
    return tuple(out)


def cfg_at(envcfg, version):
    """The QConfig for a policy version. Without a schedule it is envcfg.cfg."""
    if not envcfg.schedule:
        return envcfg.cfg
    cur = envcfg.schedule[0][1]
    for start, c in envcfg.schedule:
        if int(version or 0) >= start:
            cur = c
    return cur


def config_from_env(environ):
    """Reads QSAMPLER (default off), QSAMPLER_SEED (default 0), QSAMPLER_KEEP8_K (default 6), QSAMPLER_LOG (optional jsonl path)."""
    k = int(environ.get("QSAMPLER_KEEP8_K", "6") or 6)
    name = (environ.get("QSAMPLER", "off") or "off").strip()
    seed, log = int(environ.get("QSAMPLER_SEED", "0") or 0), environ.get("QSAMPLER_LOG") or None
    if name.startswith("sched:"):
        sched = parse_schedule(name, k)
        return EnvConfig(sched[0][1], seed, k, log, sched)
    return EnvConfig(get_config(name, k), seed, k, log)


def update_seed(base_seed, update):
    """One seed for each policy version, so the noise changes at every sync and is the same in every process."""
    h = hashlib.sha256(f"{int(base_seed)}|update|{int(update)}".encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def jsonl_logger(path):
    """A log callback that appends one json line per call. Returns None when path is empty."""
    if not path:
        return None

    def log(d):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")
    return log
