"""Post training quantization of the small GPT-2 models of the Micra project. One file, no hidden state, every function is tested in test_ptq_lib.py.

Sections
  1 model         MiniGPT2, a plain GPT-2 with nn.Linear (the HF model uses Conv1D, which the torch quantizers skip), loaded from the safetensors of an HF folder
  2 data          rows of the SFT data tokenized exactly like the training (prompt + newline, answer, end token), batches, scoring
  3 simulated     fake quantization (quantize then dequantize), fast on a GPU, used for the hyperparameter study and the sensitivity analysis
  4 real torch    torch.ao dynamic and static INT8 (CPU), torchao
  5 speed, size   timing of the forward pass, size of a model in bytes
  6 onnx          export, ONNX Runtime FP32, dynamic INT8, static INT8 with Q/DQ nodes
  7 tensorrt      FP32, FP16 and INT8 (from the Q/DQ graph) engines, needs an NVIDIA GPU, the code path is not tested without one
Quality is measured on the answers of the teacher. The two numbers are
  answer CE   cross-entropy of all answer tokens (teacher forcing), perplexity is exp of it
  action acc  share of rows in which the first token of the action word is the top-1 token, computed from the logits of the last position of  prompt + "act"
              (the only output that ONNX Runtime and TensorRT give here, so every backend has this number)"""
import copy
import io
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NEG = -1e4          # the value of the masked attention scores, exp(-1e4) is exactly 0 in float32 and it is finite in float16
SEP = "\n"          # the separator between prompt and answer in the SFT data
MAX_LEN = 1024      # rows with more tokens were dropped from the training


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 1 model
class Block(nn.Module):
    def __init__(self, d, heads, inner, eps):
        super().__init__()
        self.heads = heads
        self.ln_1 = nn.LayerNorm(d, eps=eps)
        self.c_attn = nn.Linear(d, 3 * d)
        self.attn_proj = nn.Linear(d, d)
        self.ln_2 = nn.LayerNorm(d, eps=eps)
        self.c_fc = nn.Linear(d, inner)
        self.mlp_proj = nn.Linear(inner, d)

    def forward(self, x):
        B, L, D = x.shape
        H = self.heads
        dh = D // H
        q, k, v = self.c_attn(self.ln_1(x)).split(D, dim=2)
        q = q.reshape(B, L, H, dh).transpose(1, 2)
        k = k.reshape(B, L, H, dh).transpose(1, 2)
        v = v.reshape(B, L, H, dh).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(dh))
        pos = torch.arange(L, device=x.device)
        att = att.masked_fill(pos[None, :] > pos[:, None], NEG)          # a token sees itself and the earlier tokens
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.attn_proj(y)
        h = self.c_fc(self.ln_2(x))
        h = 0.5 * h * (1.0 + torch.tanh(0.7978845608028654 * (h + 0.044715 * h * h * h)))        # gelu_new of HF GPT-2
        return x + self.mlp_proj(h)


class MiniGPT2(nn.Module):
    """GPT-2 with the weights of an HF GPT2LMHeadModel. The output head shares the weight of the token embedding (like HF) until a quantizer replaces one of them."""

    def __init__(self, vocab, d, heads, layers, n_pos, eps=1e-5, inner=None):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, heads=heads, layers=layers, n_pos=n_pos, eps=eps, inner=inner or 4 * d)
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(n_pos, d)
        self.blocks = nn.ModuleList([Block(d, heads, self.cfg["inner"], eps) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d, eps=eps)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight

    def hidden(self, ids):
        L = ids.shape[1]
        x = self.wte(ids) + self.wpe(torch.arange(L, device=ids.device))[None]
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids))

    def forward_last(self, ids, last_idx):
        """Logits of the next token at the position last_idx of every row. Right padding is safe, the attention is causal."""
        h = self.hidden(ids)
        return self.lm_head(h[torch.arange(ids.shape[0], device=ids.device), last_idx.long()])

    def forward_answer(self, ids, plen, alen):
        """Logits at the positions that predict the answer tokens. Returns (logits [B,R,V], targets [B,R], valid [B,R])."""
        B, L = ids.shape
        R = int(alen.max())
        j = torch.arange(R, device=ids.device)[None, :]
        pos = (plen[:, None] - 1 + j).clamp(max=L - 1)
        hs = self.hidden(ids)[torch.arange(B, device=ids.device)[:, None], pos]
        tgt = ids.gather(1, (plen[:, None] + j).clamp(max=L - 1))
        return self.lm_head(hs), tgt, j < alen[:, None]


def _read_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def load_mini(model_dir):
    """Reads config.json and model.safetensors of an HF folder, no transformers needed."""
    from safetensors.torch import load_file
    c = _read_config(model_dir)
    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    sd = {k[len("transformer."):] if k.startswith("transformer.") else k: v.float() for k, v in sd.items()}
    m = MiniGPT2(c["vocab_size"], c["n_embd"], c["n_head"], c["n_layer"], c["n_positions"], c.get("layer_norm_epsilon", 1e-5), c.get("n_inner"))
    with torch.no_grad():
        m.wte.weight.copy_(sd["wte.weight"])
        m.wpe.weight.copy_(sd["wpe.weight"])
        for i, blk in enumerate(m.blocks):
            p = f"h.{i}."
            for dst, src in ((blk.c_attn, "attn.c_attn"), (blk.attn_proj, "attn.c_proj"), (blk.c_fc, "mlp.c_fc"), (blk.mlp_proj, "mlp.c_proj")):
                dst.weight.copy_(sd[p + src + ".weight"].t())                 # Conv1D stores [in, out], Linear stores [out, in]
                dst.bias.copy_(sd[p + src + ".bias"])
            for dst, src in ((blk.ln_1, "ln_1"), (blk.ln_2, "ln_2")):
                dst.weight.copy_(sd[p + src + ".weight"])
                dst.bias.copy_(sd[p + src + ".bias"])
        m.ln_f.weight.copy_(sd["ln_f.weight"])
        m.ln_f.bias.copy_(sd["ln_f.bias"])
        head = sd.get("lm_head.weight")
        if head is not None and not torch.equal(head, sd["wte.weight"]):
            m.lm_head.weight = nn.Parameter(head.clone())                   # an untied checkpoint
    return m.eval()


def load_hf(model_dir):
    """The original HF model, used only to check MiniGPT2 and to show the Conv1D to Linear conversion."""
    from transformers import GPT2LMHeadModel
    try:
        return GPT2LMHeadModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    except TypeError:
        return GPT2LMHeadModel.from_pretrained(model_dir, torch_dtype=torch.float32).eval()


def hf_conv1d_to_linear(hf):
    """In place, every Conv1D (weight [in, out]) of an HF GPT-2 becomes an nn.Linear (weight [out, in]) with the transposed weight. The outputs do not change. Returns the number of replaced modules."""
    from transformers.pytorch_utils import Conv1D
    n = 0
    for _, mod in list(hf.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, Conv1D):
                lin = nn.Linear(child.weight.shape[0], child.weight.shape[1])
                lin.weight.data = child.weight.data.t().contiguous()
                lin.bias.data = child.bias.data.clone()
                setattr(mod, cname, lin)
                n += 1
    return n


def linear_names(model):
    """Names of every nn.Linear of the model, in the order of the forward pass (the output head is last)."""
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def quant_targets(model, embeddings=True):
    """The modules that a quantizer may replace. Linear layers of the blocks, the output head and (optionally) the token embedding."""
    t = [n for n in linear_names(model) if n != "lm_head"] + ["lm_head"]
    return t + (["wte"] if embeddings else [])


def get_module(model, name):
    m = model
    for part in name.split("."):
        m = getattr(m, part)
    return m


def set_module(model, name, new):
    parent = get_module(model, name.rsplit(".", 1)[0]) if "." in name else model
    setattr(parent, name.rsplit(".", 1)[-1], new)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 2 data
def read_jsonl(path, n=None, seed=0):
    """Rows of a jsonl file, all of them or a random sample of n rows (reservoir sampling, one pass, the same rows for the same seed)."""
    rng = random.Random(seed)
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if n is None or len(out) < n:
                out.append(json.loads(line))
            else:
                j = rng.randint(0, i)
                if j < n:
                    out[j] = json.loads(line)
    return out


def tokenize_rows(rows, tok, max_len=MAX_LEN):
    """Like the SFT training. prompt + newline, then the answer, then the end token. Rows with more than max_len tokens or with an answer that is not  act <word>  are dropped.
    Returns a list of dicts  p (prompt ids), a (answer ids with the end token), role."""
    eos = tok.eos_token_id
    act = tok("act", add_special_tokens=False)["input_ids"][0]
    P = tok([r["prompt"] + SEP for r in rows], add_special_tokens=False)["input_ids"]
    A = tok([r["answer"] for r in rows], add_special_tokens=False)["input_ids"]
    out = []
    for r, p, a in zip(rows, P, A):
        a = a + [eos]
        if len(p) + len(a) > max_len or len(a) < 3 or a[0] != act:
            continue
        out.append({"p": np.asarray(p, dtype=np.int64), "a": np.asarray(a, dtype=np.int64), "role": r.get("role", "")})
    return out


def make_batches(rows, bs, device="cpu", pad_id=50256):
    """Batches sorted by length, right padded. Yields dicts  ids [B,L], plen [B], alen [B]."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["p"]) + len(rows[i]["a"]))
    for s in range(0, len(order), bs):
        part = [rows[i] for i in order[s:s + bs]]
        L = max(len(r["p"]) + len(r["a"]) for r in part)
        ids = torch.full((len(part), L), pad_id, dtype=torch.long)
        for k, r in enumerate(part):
            seq = np.concatenate([r["p"], r["a"]])
            ids[k, :len(seq)] = torch.from_numpy(seq)
        yield {"ids": ids.to(device), "plen": torch.tensor([len(r["p"]) for r in part], device=device), "alen": torch.tensor([len(r["a"]) for r in part], device=device)}


def last_inputs(rows):
    """The input of the last-position scoring. ids = prompt + the token  act , target = the first token of the action word."""
    out = []
    for r in rows:
        out.append({"ids": np.concatenate([r["p"], r["a"][:1]]), "target": int(r["a"][1])})
    return out


def eval_answer(model, rows, bs=16, device="cpu"):
    """Teacher forced quality of a torch model on tokenized rows. Returns ce, ppl, token accuracy, action accuracy and action CE."""
    model.eval()
    tot = nll_sum = hit = a_hit = a_nll = n_act = 0.0
    with torch.no_grad():
        for b in make_batches(rows, bs, device):
            logits, tgt, valid = model.forward_answer(b["ids"], b["plen"], b["alen"])
            lp = torch.log_softmax(logits.float(), dim=-1)
            nll = -lp.gather(-1, tgt[..., None]).squeeze(-1)
            nll_sum += float((nll * valid).sum())
            tot += float(valid.sum())
            hit += float(((lp.argmax(-1) == tgt) & valid).sum())
            a_hit += float((lp[:, 1].argmax(-1) == tgt[:, 1]).sum())
            a_nll += float(nll[:, 1].sum())
            n_act += len(tgt)
    ce = nll_sum / tot
    return {"ce": ce, "ppl": math.exp(ce), "tok_acc": hit / tot, "act_acc": a_hit / n_act, "act_ce": a_nll / n_act, "rows": int(n_act)}


def eval_last(fn, rows, bs=16, pad_id=50256):
    """Action quality from the last position logits. fn(ids [B,L] int64 numpy, last_idx [B] int64 numpy) returns logits [B,V] as a numpy array (any backend)."""
    items = last_inputs(rows)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    hit = nll = 0.0
    for s in range(0, len(order), bs):
        part = [items[i] for i in order[s:s + bs]]
        L = max(len(x["ids"]) for x in part)
        ids = np.full((len(part), L), pad_id, dtype=np.int64)
        for k, x in enumerate(part):
            ids[k, :len(x["ids"])] = x["ids"]
        last = np.array([len(x["ids"]) - 1 for x in part], dtype=np.int64)
        logits = np.asarray(fn(ids, last), dtype=np.float64)
        tgt = np.array([x["target"] for x in part])
        m = logits.max(-1, keepdims=True)
        lse = (m[:, 0] + np.log(np.exp(logits - m).sum(-1)))
        nll += float((lse - logits[np.arange(len(part)), tgt]).sum())
        hit += float((logits.argmax(-1) == tgt).sum())
    return {"act_acc": hit / len(items), "act_ce": nll / len(items), "rows": len(items)}


def torch_last_fn(model, device="cpu", dtype=None):
    """Adapter of a torch model for eval_last."""
    def fn(ids, last):
        with torch.no_grad():
            x = torch.from_numpy(ids).to(device)
            out = model.forward_last(x, torch.from_numpy(last).to(device))
        return out.float().cpu().numpy()
    return fn


def calib_batches(rows, n, bs, device="cpu", seed=0):
    """n rows of the calibration set in batches, always the same rows for the same seed."""
    rng = random.Random(seed)
    pick = rows if n >= len(rows) else rng.sample(rows, n)
    return list(make_batches(pick, bs, device))


def random_token_rows(rows, vocab, seed=0):
    """A control for the calibration data. The same lengths as the real rows but random tokens (no structure of the game)."""
    g = np.random.RandomState(seed)
    return [{"p": g.randint(0, vocab, len(r["p"])).astype(np.int64), "a": g.randint(0, vocab, len(r["a"])).astype(np.int64), "role": "noise"} for r in rows]


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 3 simulated quantization
def qrange(bits, symmetric):
    if symmetric:
        q = 2 ** (bits - 1) - 1
        return -q, q                                    # restricted symmetric range, for 8 bits -127 to 127
    return 0, 2 ** bits - 1                             # unsigned affine range


def calc_qparams(lo, hi, bits, symmetric):
    """Scale and zero point from the observed range [lo, hi] (tensors of any shape). Affine ranges always contain zero."""
    qmin, qmax = qrange(bits, symmetric)
    if symmetric:
        scale = torch.maximum(lo.abs(), hi.abs()).clamp_min(1e-12) / qmax
        return scale, torch.zeros_like(scale), qmin, qmax
    lo, hi = torch.minimum(lo, torch.zeros_like(lo)), torch.maximum(hi, torch.zeros_like(hi))
    scale = ((hi - lo) / (qmax - qmin)).clamp_min(1e-12)
    zp = torch.round(qmin - lo / scale).clamp(qmin, qmax)
    return scale, zp, qmin, qmax


def fake_quant(x, scale, zp, qmin, qmax):
    return (torch.clamp(torch.round(x / scale) + zp, qmin, qmax) - zp) * scale


def quant_weight(w, bits, symmetric=True, per_channel=True, obs="minmax"):
    """Fake quantized copy of a weight [rows, cols]. Per channel means one scale for every row. obs 'mse' searches the clipping of the range that gives the smallest error."""
    if per_channel:
        lo, hi = w.amin(dim=1, keepdim=True), w.amax(dim=1, keepdim=True)
    else:
        lo, hi = w.amin(), w.amax()
    if obs == "minmax":
        s, z, qmin, qmax = calc_qparams(lo, hi, bits, symmetric)
        return fake_quant(w, s, z, qmin, qmax)
    best, best_err = None, None
    for c in torch.linspace(0.5, 1.0, 11):
        s, z, qmin, qmax = calc_qparams(lo * c, hi * c, bits, symmetric)
        wq = fake_quant(w, s, z, qmin, qmax)
        err = ((wq - w) ** 2).sum(dim=1, keepdim=True) if per_channel else ((wq - w) ** 2).sum()
        if best is None:
            best, best_err = wq, err
        else:
            take = err < best_err
            best = torch.where(take, wq, best)
            best_err = torch.where(take, err, best_err)
    return best


class ActObs:
    """Observer of an activation range. minmax keeps the global min and max, ema a moving average of the batch min and max (momentum 0.1), percentile the mean of the batch percentiles."""

    def __init__(self, mode="minmax", pct=99.9):
        self.mode, self.pct, self.lo, self.hi, self.n = mode, pct, None, None, 0

    def update(self, x):
        x = x.detach().float()
        if self.mode == "percentile":
            flat = x.reshape(-1)
            if flat.numel() > 1_000_000:
                flat = flat[:: flat.numel() // 1_000_000 + 1]
            lo = torch.quantile(flat, (100 - self.pct) / 100)
            hi = torch.quantile(flat, self.pct / 100)
        else:
            lo, hi = x.min(), x.max()
        if self.lo is None:
            self.lo, self.hi = lo, hi
        elif self.mode == "minmax":
            self.lo, self.hi = torch.minimum(self.lo, lo), torch.maximum(self.hi, hi)
        elif self.mode == "ema":
            self.lo, self.hi = 0.9 * self.lo + 0.1 * lo, 0.9 * self.hi + 0.1 * hi
        else:
            self.lo, self.hi = (self.lo * self.n + lo) / (self.n + 1), (self.hi * self.n + hi) / (self.n + 1)
        self.n += 1


DEFAULT_CFG = dict(w_bits=8, w_sym=True, w_pc=True, w_obs="minmax", a_mode="none", a_bits=8, a_sym=False, a_obs="minmax", a_gran="tensor", a_pct=99.9)


class FQLinear(nn.Module):
    """nn.Linear with a fake quantized weight and optionally fake quantized input. a_mode  none | static (range from the calibration data) | dynamic (range of the current input)."""

    def __init__(self, lin, cfg):
        super().__init__()
        self.cfg = {**DEFAULT_CFG, **cfg}
        c = self.cfg
        self.weight, self.bias = lin.weight, lin.bias
        with torch.no_grad():
            wq = quant_weight(lin.weight.detach(), c["w_bits"], c["w_sym"], c["w_pc"], c["w_obs"]) if c["w_bits"] else lin.weight.detach().clone()
        self.register_buffer("w_q", wq, persistent=False)
        self.obs = ActObs(c["a_obs"], c["a_pct"]) if c["a_mode"] == "static" else None
        self.calibrating, self.a_params = False, None

    def finalize(self):
        if self.obs is not None:
            c = self.cfg
            self.a_params = calc_qparams(self.obs.lo, self.obs.hi, c["a_bits"], c["a_sym"])

    def _act(self, x):
        c = self.cfg
        if c["a_mode"] == "none":
            return x
        if c["a_mode"] == "static":
            assert self.a_params is not None, "static activation quantization needs calibrate_fq first"
            s, z, qmin, qmax = self.a_params
            return fake_quant(x, s.to(x), z.to(x), qmin, qmax)
        if c["a_gran"] == "token":
            lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
        else:
            lo, hi = x.amin(), x.amax()
        s, z, qmin, qmax = calc_qparams(lo, hi, c["a_bits"], c["a_sym"])
        return fake_quant(x, s, z, qmin, qmax)

    def forward(self, x):
        if self.calibrating:
            if self.obs is not None:
                self.obs.update(x)
            return F.linear(x, self.weight, self.bias)
        return F.linear(self._act(x), self.w_q.to(x.dtype), self.bias)


class FQEmbedding(nn.Module):
    """nn.Embedding with a fake quantized table. Per channel means one scale for every row of the table (every token)."""

    def __init__(self, emb, cfg):
        super().__init__()
        self.cfg = {**DEFAULT_CFG, **cfg}
        c = self.cfg
        self.weight = emb.weight
        with torch.no_grad():
            wq = quant_weight(emb.weight.detach(), c["w_bits"], c["w_sym"], c["w_pc"], c["w_obs"]) if c["w_bits"] else emb.weight.detach().clone()
        self.register_buffer("w_q", wq, persistent=False)
        self.calibrating = False

    def finalize(self):
        pass

    def forward(self, ids):
        return F.embedding(ids, self.weight if self.calibrating else self.w_q)


def fq_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (FQLinear, FQEmbedding))]


def apply_fq(model, cfg, targets=None, per_target=None):
    """A deep copy of model in which the target modules are fake quantized. targets None means all of quant_targets. per_target maps a name to a config that replaces cfg for that module."""
    m = copy.deepcopy(model).eval()
    for name in (quant_targets(m) if targets is None else targets):
        old = get_module(m, name)
        c = {**cfg, **((per_target or {}).get(name) or {})}
        set_module(m, name, FQEmbedding(old, c) if isinstance(old, nn.Embedding) else FQLinear(old, c))
    return m


def calibrate_fq(model, batches):
    """Runs the float model on the calibration batches, the static observers record the ranges, then the ranges are fixed."""
    mods = fq_modules(model)
    if not any(getattr(m, "obs", None) is not None for _, m in mods):
        return model
    for _, m in mods:
        m.calibrating = True
    with torch.no_grad():
        for b in batches:
            model.forward_answer(b["ids"], b["plen"], b["alen"])
    for _, m in mods:
        m.calibrating = False
        m.finalize()
    return model


def layer_sqnr(model, name, cfg, batches, n_batches=2):
    """SQNR in dB of the output of one layer, float against fake quantized, on real inputs. Higher is better."""
    layer = get_module(model, name)
    if isinstance(layer, nn.Embedding):
        w = layer.weight.detach()
        wq = quant_weight(w, cfg.get("w_bits", 8), cfg.get("w_sym", True), cfg.get("w_pc", True), cfg.get("w_obs", "minmax"))
        return float(20 * torch.log10(w.norm() / (wq - w).norm().clamp_min(1e-20)))
    store = []
    h = layer.register_forward_hook(lambda mod, inp, out: store.append(inp[0].detach()))
    with torch.no_grad():
        for b in batches[:n_batches]:
            model.forward_answer(b["ids"], b["plen"], b["alen"])
    h.remove()
    fq_layer = FQLinear(layer, cfg)
    if fq_layer.obs is not None:
        fq_layer.calibrating = True
        for x in store:
            fq_layer(x)
        fq_layer.calibrating = False
        fq_layer.finalize()
    num = den = 0.0
    with torch.no_grad():
        for x in store:
            y = layer(x)
            e = fq_layer(x) - y
            num += float((y ** 2).sum())
            den += float((e ** 2).sum())
    return 10 * math.log10(num / max(den, 1e-30))


def fq_size_bytes(model):
    """Size of a fake quantized model if it were stored with real integers. Quantized layers count bits/8 per weight and 4 bytes per scale, everything else is float32."""
    seen, total, counted = set(), 0, set()
    for _, m in fq_modules(model):
        c = m.cfg
        bits = c["w_bits"] or 32
        rows = m.weight.shape[0]
        key = (id(m.weight), c["w_bits"], c["w_sym"], c["w_pc"], c["w_obs"])
        if key not in counted:                           # the tied table and head with the same settings hold the same integers, they are stored once
            counted.add(key)
            total += m.weight.numel() * bits / 8 + (4 * (rows if c["w_pc"] else 1) * (2 if not c["w_sym"] else 1) if c["w_bits"] else 0)
        seen.add(id(m.weight))
        if getattr(m, "bias", None) is not None:
            total += m.bias.numel() * 4
            seen.add(id(m.bias))
    fq_ids = set(seen)
    for _, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)) and id(mod.weight) in fq_ids:
            total += mod.weight.numel() * 4          # a float module that shared its weight with a quantized one needs its own float copy now
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * 4
    return total


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 4 real torch quantization
def pick_backend(prefer=("fbgemm", "x86", "onednn", "qnnpack")):
    eng = torch.backends.quantized.supported_engines
    for b in prefer:
        if b in eng:
            return b
    raise RuntimeError(f"no quantized engine, supported {eng}")


def torch_dynamic_int8(model, embeddings=False, per_channel=False):
    """torch.ao dynamic quantization. Weights INT8, the activations are quantized on the fly. embeddings=True also stores the token table in 8 bits.
    per_channel=True gives every output row its own weight scale. The default is one scale per matrix, which breaks a model with outlier weights like the 124M GPT-2."""
    import warnings
    from torch.ao.quantization import quantize_dynamic, float_qparams_weight_only_qconfig, default_dynamic_qconfig, per_channel_dynamic_qconfig
    pick = pick_backend()
    torch.backends.quantized.engine = pick
    spec = {nn.Linear: per_channel_dynamic_qconfig if per_channel else default_dynamic_qconfig}
    m = copy.deepcopy(model).eval()
    if embeddings:
        m.lm_head.weight = nn.Parameter(m.lm_head.weight.detach().clone())          # untie, the table and the head are quantized separately
        spec[nn.Embedding] = float_qparams_weight_only_qconfig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return quantize_dynamic(m, spec, dtype=torch.qint8)


class QStubLinear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        from torch.ao.quantization import QuantStub, DeQuantStub
        self.quant, self.linear, self.dequant = QuantStub(), lin, DeQuantStub()

    def forward(self, x):
        return self.dequant(self.linear(self.quant(x)))


def make_qconfig(act_obs="minmax", act_scheme="affine", w_per_channel=True, backend=None):
    from torch.ao.quantization import QConfig, MinMaxObserver, MovingAverageMinMaxObserver, HistogramObserver, PerChannelMinMaxObserver
    backend = backend or pick_backend()
    cls = {"minmax": MinMaxObserver, "ema": MovingAverageMinMaxObserver, "hist": HistogramObserver}[act_obs]
    qs = torch.per_tensor_affine if act_scheme == "affine" else torch.per_tensor_symmetric
    act = cls.with_args(dtype=torch.quint8, qscheme=qs, reduce_range=(backend == "fbgemm"))
    w = PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric) if w_per_channel else MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    return QConfig(activation=act, weight=w)


def torch_static_int8(model, batches, act_obs="minmax", act_scheme="affine", w_per_channel=True, backend=None, targets=None):
    """torch.ao static quantization in eager mode. Every target Linear gets its own quantize and dequantize stub, the activation ranges come from the calibration batches.
    LayerNorm, softmax, GELU and the embeddings stay in float."""
    import warnings
    from torch.ao.quantization import prepare, convert
    backend = backend or pick_backend()
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).eval()
    m.lm_head.weight = nn.Parameter(m.lm_head.weight.detach().clone())
    qc = make_qconfig(act_obs, act_scheme, w_per_channel, backend)
    for name in (targets or linear_names(m)):
        w = QStubLinear(get_module(m, name))
        w.qconfig = qc
        set_module(m, name, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepare(m, inplace=True)
        with torch.no_grad():
            for b in batches:
                m.forward_answer(b["ids"], b["plen"], b["alen"])
        convert(m, inplace=True)
    return m


def torchao_quantize(model, kind="int8_weight_only"):
    """torchao quantize_ with a named recipe. Returns (model, '') or (None, error text), because the recipe names change between torchao versions and some need a GPU."""
    try:
        import torchao.quantization as tq
        m = copy.deepcopy(model).eval()
        m.lm_head.weight = nn.Parameter(m.lm_head.weight.detach().clone())
        cfgs = {"int8_weight_only": "Int8WeightOnlyConfig", "int8_dynamic": "Int8DynamicActivationInt8WeightConfig", "int4_weight_only": "Int4WeightOnlyConfig"}
        cfg = getattr(tq, cfgs[kind])()
        tq.quantize_(m, cfg, filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear))
        return m, ""
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 5 speed and size
def state_bytes(model):
    """Size of the state dict when it is saved with torch.save. Tensors that share storage (the tied head and the token table) are stored once."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


def bench(fn, warmup=3, iters=10, sync=None):
    """Median time of fn() in milliseconds."""
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def bench_torch_last(model, vocab, B=16, L=384, device="cpu", warmup=3, iters=10, dtype=None):
    """Milliseconds of one forward pass for B rows of L tokens, the logits of the last position."""
    ids = torch.randint(0, vocab, (B, L), device=device)
    last = torch.full((B,), L - 1, device=device)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else None

    def run():
        with torch.no_grad():
            model.forward_last(ids, last)
    return bench(run, warmup, iters, sync)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 6 onnx
class LastLogits(nn.Module):
    """The graph that is exported. Input ids int32 [B,L] and last_idx int32 [B], output logits float32 [B,V] of the last real position."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, ids, last_idx):
        return self.m.forward_last(ids.long(), last_idx.long())


def export_onnx(model, path, L=64, B=2, opset=17, dtype=None, device="cpu"):
    """Exports LastLogits with dynamic batch and sequence length. Three attempts, the TorchScript exporter, the exporter of an older torch without the dynamo argument, the dynamo exporter.
    Returns the name of the attempt that worked. dtype=torch.float16 (and device cuda) exports a graph whose tensors are float16, this is how an FP16 engine is made
    with a TensorRT that has no precision flags (the inputs stay int32, the output is float16)."""
    import warnings
    m = copy.deepcopy(model).eval().to(device)
    if dtype is not None:
        m = m.to(dtype)
    wrap = LastLogits(m).eval()
    ids = torch.randint(0, model.cfg["vocab"], (B, L), dtype=torch.int32, device=device)
    last = torch.full((B,), L - 1, dtype=torch.int32, device=device)
    names = dict(input_names=["input_ids", "last_idx"], output_names=["logits"])
    axes = {"input_ids": {0: "batch", 1: "seq"}, "last_idx": {0: "batch"}, "logits": {0: "batch"}}

    def dyn():
        b, q = torch.export.Dim("batch", min=1, max=256), torch.export.Dim("seq", min=2, max=MAX_LEN)
        return {"ids": {0: b, 1: q}, "last_idx": {0: b}}
    attempts = [("torchscript", lambda: torch.onnx.export(wrap, (ids, last), path, opset_version=opset, dynamo=False, dynamic_axes=axes, **names)),
                ("legacy", lambda: torch.onnx.export(wrap, (ids, last), path, opset_version=opset, dynamic_axes=axes, **names)),
                ("dynamo", lambda: torch.onnx.export(wrap, (ids, last), path, opset_version=max(opset, 18), dynamo=True, dynamic_shapes=dyn(), **names))]
    err = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, run in attempts:
            try:
                run()
                return name
            except Exception as e:
                err.append(f"{name} {type(e).__name__} {str(e)[:150]}")
    raise RuntimeError("ONNX export failed. " + " | ".join(err))


def ort_session(path, providers=("CPUExecutionProvider",), threads=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=list(providers))


def ort_last_fn(sess):
    def fn(ids, last):
        return sess.run(None, {"input_ids": ids.astype(np.int32), "last_idx": last.astype(np.int32)})[0]
    return fn


def bench_ort_last(sess, vocab, B=16, L=384, warmup=3, iters=10):
    ids = np.random.randint(0, vocab, (B, L)).astype(np.int32)
    last = np.full((B,), L - 1, dtype=np.int32)
    return bench(lambda: sess.run(None, {"input_ids": ids, "last_idx": last}), warmup, iters)


def attention_matmuls(onnx_path):
    """Names of the MatMul nodes whose second input is not a weight (the products query x key and probability x value). They are not quantized, only the weight matmuls are."""
    import onnx
    g = onnx.load(onnx_path).graph
    inits = {i.name for i in g.initializer}
    return [n.name for n in g.node if n.op_type == "MatMul" and n.input[1] not in inits]


def layer_nodes(onnx_path, layers):
    """Names of the MatMul and Gather nodes of the given layers of the torch model. The TorchScript exporter names a node after the module path, for example /blocks.3/c_fc/MatMul
    for the layer blocks.3.c_fc (the list index stays together with its list name, the modules are separated by a slash). Raises when a layer matches no node, for example with an exporter
    that does not keep the module names."""
    import re
    import onnx
    g = onnx.load(onnx_path).graph
    out = []
    for layer in layers:
        tag = "/" + re.sub(r"^(\w+\.\d+)\.", r"\1/", layer) + "/"
        hit = [n.name for n in g.node if n.op_type in ("MatMul", "Gather") and tag in n.name]
        if not hit:
            raise RuntimeError(f"no ONNX node found for the layer {layer}, the names in the graph look like {[n.name for n in g.node if n.op_type == 'MatMul'][:2]}")
        out += hit
    return out


def onnx_dynamic_int8(src, dst, per_channel=False):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=per_channel, extra_options={"MatMulConstBOnly": True})


def onnx_static_qdq(src, dst, calib_rows, n=128, method="minmax", per_channel=True, symmetric=True, seed=0, embeddings=False, exclude_layers=(), n_hist=32):
    """Static INT8 with Q/DQ nodes. The calibration reader feeds n real rows (prompt + the token  act ). method  minmax | entropy | percentile.
    embeddings=True also quantizes the token and position tables (the Gather nodes), without it the tables stay float and are most of the file.
    n_hist caps the number of calibration rows of the histogram methods. They keep the activations of all rows in memory at the same time (tens of GB for 128 rows of a 124M model).
    exclude_layers is a list of layer names of the torch model (for example blocks.3.c_fc or lm_head), their matrix products stay float. This is the sensitivity analysis for ONNX."""
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    if method == "minmax":                                   # the min max calibrator accepts samples of different lengths, rows from the whole range of lengths
        pool = calib_rows if n >= len(calib_rows) else random.Random(seed).sample(calib_rows, n)
        feeds = [(x["ids"], len(x["ids"]) - 1) for x in last_inputs(pool)]
    else:                                                    # the histogram calibrators (percentile, entropy) stack the activations of all samples, so all samples need one length.
        allx = last_inputs(calib_rows)                       # n rows of similar length (a block around the median), the shorter ones are right padded, at most a few percent of the tokens
        order = sorted(range(len(allx)), key=lambda i: len(allx[i]["ids"]))
        n_use = min(n, n_hist, len(order))
        start = max(0, min(len(order) // 2 - n_use // 2, len(order) - n_use))
        block = [allx[i] for i in order[start:start + n_use]]
        L = max(len(x["ids"]) for x in block)
        feeds = [(np.concatenate([x["ids"], np.full(L - len(x["ids"]), 50256, dtype=np.int64)]), len(x["ids"]) - 1) for x in block]
    try:                                                    # the recommended shape inference and graph clean up before a static quantization
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = src + ".pre.onnx"
        quant_pre_process(src, pre)
        src_q = pre
    except Exception:
        src_q = src

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input_ids": ids[None].astype(np.int32), "last_idx": np.array([last], dtype=np.int32)} for ids, last in feeds])

        def get_next(self):
            return next(self.it, None)

    skip = list(attention_matmuls(src_q)) + (layer_nodes(src_q, exclude_layers) if exclude_layers else [])
    cm = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy, "percentile": CalibrationMethod.Percentile}[method]
    try:
        quantize_static(src_q, dst, Reader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=per_channel,
                        op_types_to_quantize=["MatMul"] + (["Gather"] if embeddings else []), nodes_to_exclude=skip, calibrate_method=cm,
                        extra_options={"ActivationSymmetric": symmetric, "WeightSymmetric": True})
    finally:
        if src_q != src and os.path.exists(src_q):
            os.remove(src_q)                              # the pre-processed copy is as big as the model, do not keep it on the disk


def file_mb(path):
    return os.path.getsize(path) / 1e6


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- 7 tensorrt
def trt_available():
    try:
        import tensorrt  # noqa
        return torch.cuda.is_available()
    except Exception:
        return False


def trt_weak_typing():
    """True when this TensorRT still has the precision flags FP16 and INT8 of the builder config (TensorRT 10 and older). TensorRT 11 removed them. There the network is strongly typed,
    the precision comes from the types in the ONNX graph (an FP16 graph for FP16) and from the Q/DQ nodes (INT8)."""
    import tensorrt as trt
    return hasattr(trt.BuilderFlag, "FP16")


def trt_build(onnx_path, engine_path, precision="fp16", L_min=2, L_opt=384, L_max=MAX_LEN, B_min=1, B_opt=16, B_max=32, workspace_gb=None):
    """Builds and saves a TensorRT engine from an ONNX file. precision  fp32 | fp16 | int8.
    With the precision flags (TensorRT 10 and older) fp16 and int8 set the flags, an int8 build needs an ONNX file with Q/DQ nodes. Without them (TensorRT 11) the network is strongly typed,
    the caller gives an FP16 ONNX graph for fp16 and the Q/DQ graph for int8, and the precision argument only names the engine.
    It is tested only through the runs on Kaggle, this computer has no NVIDIA GPU. Returns the build time in seconds."""
    import tensorrt as trt
    t0 = time.time()
    weak = hasattr(trt.BuilderFlag, "FP16")
    ndf = trt.NetworkDefinitionCreationFlag
    flags = 0
    if hasattr(ndf, "EXPLICIT_BATCH"):
        flags |= 1 << int(ndf.EXPLICIT_BATCH)
    if not weak and hasattr(ndf, "STRONGLY_TYPED"):
        flags |= 1 << int(ndf.STRONGLY_TYPED)
    msgs = []
    if hasattr(trt, "ILogger"):
        class _Log(trt.ILogger):                      # keeps the TensorRT messages, so a failed build can say why
            def __init__(self):
                trt.ILogger.__init__(self)

            def log(self, severity, msg):
                msgs.append(str(msg))
                if severity <= trt.ILogger.WARNING:
                    print("[TRT]", msg, flush=True)
        logger = _Log()
    else:
        logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("TensorRT could not parse the ONNX file. " + " | ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    if workspace_gb is None:                          # a big network (124M) needs several GB of builder workspace, take most of the free GPU memory
        try:
            ws = int(min(torch.cuda.mem_get_info()[0] * 0.7, 12 * (1 << 30)))
        except Exception:
            ws = 2 << 30
    else:
        ws = int(workspace_gb * (1 << 30))
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws)
    if weak:
        if precision in ("fp16", "int8"):
            cfg.set_flag(trt.BuilderFlag.FP16)
        if precision == "int8":
            cfg.set_flag(trt.BuilderFlag.INT8)
    prof = builder.create_optimization_profile()
    prof.set_shape("input_ids", (B_min, L_min), (B_opt, L_opt), (B_max, L_max))
    prof.set_shape("last_idx", (B_min,), (B_opt,), (B_max,))
    cfg.add_optimization_profile(prof)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError("TensorRT build failed. Last messages | " + " | ".join(m.replace(chr(10), " ")[:300] for m in msgs[-4:]))
    with open(engine_path, "wb") as f:
        f.write(bytes(blob))
    return time.time() - t0


class TRTRunner:
    """Runs a saved engine with torch CUDA tensors as the buffers on its own CUDA stream. The dtypes of the input and output tensors are read from the engine
    (ids and last_idx int32 or int64, logits float32 or float16)."""

    def __init__(self, engine_path, vocab):
        import tensorrt as trt
        self.trt, self.vocab = trt, vocab
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        tdt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
        self.out_dtype = tdt.get(self.engine.get_tensor_dtype("logits"), torch.float32)
        self.ids_dtype = tdt.get(self.engine.get_tensor_dtype("input_ids"), torch.int32)
        self.last_dtype = tdt.get(self.engine.get_tensor_dtype("last_idx"), torch.int32)
        self.stream = torch.cuda.Stream()

    def __call__(self, ids, last):
        ids, last = ids.to(self.ids_dtype).contiguous(), last.to(self.last_dtype).contiguous()
        B, L = ids.shape
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)                       # the inputs were made on the current stream
        with torch.cuda.stream(self.stream):
            out = torch.empty((B, self.vocab), dtype=self.out_dtype, device="cuda")
            self.ctx.set_input_shape("input_ids", (B, L))
            self.ctx.set_input_shape("last_idx", (B,))
            self.ctx.set_tensor_address("input_ids", ids.data_ptr())
            self.ctx.set_tensor_address("last_idx", last.data_ptr())
            self.ctx.set_tensor_address("logits", out.data_ptr())
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        cur.wait_stream(self.stream)
        for t in (ids, last, out):
            t.record_stream(cur)
        return out

    def last_fn(self):
        def fn(ids, last):
            r = self(torch.from_numpy(ids.astype(np.int32)).cuda(), torch.from_numpy(last.astype(np.int32)).cuda())
            torch.cuda.synchronize()
            return r.float().cpu().numpy()
        return fn

    def bench(self, B=16, L=384, warmup=5, iters=20):
        ids = torch.randint(0, self.vocab, (B, L), dtype=torch.int32, device="cuda")
        last = torch.full((B,), L - 1, dtype=torch.int32, device="cuda")
        return bench(lambda: self(ids, last), warmup, iters, torch.cuda.synchronize)
