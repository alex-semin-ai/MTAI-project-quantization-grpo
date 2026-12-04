"""Tests of lib_backends.py and of the library cases of quant_sampler.py. Needs torch. The parts for torchao and nvidia-modelopt run when the package imports, else they print SKIP.
Run with a python that has the libraries   python tests/test_lib_backends.py"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib_backends as lb  # noqa: E402
import quant_sampler as qs  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else "   " + str(detail)))
    if not ok:
        FAILED.append(name)


def have(mod):
    try:
        __import__(mod)
        return True
    except Exception as e:
        print(f"SKIP the tests of {mod}, import failed. {type(e).__name__}: {str(e)[:100]}")
        return False


torch.manual_seed(0)
X = torch.randn(288, 96) * 0.05                  # [C, K] like a c_attn weight seen as [out, in], K = 96 is not a multiple of 64
X0 = X.clone()
print("versions", lb.backend_versions())


def levels_per_group(q, group):
    """Largest number of distinct values in one group of one row."""
    C, K = q.shape
    worst = 0
    for s in range(0, K, group):
        blk = q[:, s:s + group]
        worst = max(worst, max(len(torch.unique(blk[r])) for r in range(C)))
    return worst


# ----------------------------------------------------------------------------------------------------------- torchao
if have("torchao"):
    for bits in (8, 6, 5, 4, 3, 2):
        q = lb.torchao_fake_quant(X, bits, 0)
        step = X.abs().amax(dim=1, keepdim=True) / (2 ** (bits - 1) - 0.5)
        ok_err = bool(((q - X).abs() <= step * 1.001).all())
        check(f"torchao int{bits} per channel, shape kept, error at most one step, at most {2 ** bits} levels per row",
              q.shape == X.shape and ok_err and levels_per_group(q, X.shape[1]) <= 2 ** bits, float(((q - X).abs() / step).max()))
    for bits, group in ((4, 32), (4, 64), (4, 128), (3, 32), (3, 64), (2, 32)):
        q = lb.torchao_fake_quant(X, bits, group)
        check(f"torchao int{bits} groups of {group}. shape kept, at most {2 ** bits} levels per group", q.shape == X.shape and levels_per_group(q, group) <= 2 ** bits, levels_per_group(q, group))
    # the ragged last group (columns 64 to 95) gets a scale from its own 32 columns only
    q64 = lb.torchao_fake_quant(X, 4, 64)
    last = X[:, 64:]
    step_last = last.abs().amax(dim=1, keepdim=True) / (2 ** 3 - 0.5)
    check("torchao int4 groups of 64 on 96 columns. the ragged last group has its own scale (error at most one step of that group)", bool(((q64[:, 64:] - last).abs() <= step_last * 1.001).all()))
    check("torchao is deterministic and does not change its input", torch.equal(lb.torchao_fake_quant(X, 4, 32), lb.torchao_fake_quant(X, 4, 32)) and torch.equal(X, X0))
    err = {g: float((lb.torchao_fake_quant(X, 4, g) - X).pow(2).mean().sqrt()) for g in (32, 64, 128)}
    check("smaller groups give a smaller error (groups of 32 below groups of 128)", err[32] < err[128], err)
    err_b = {b: float((lb.torchao_fake_quant(X, b, 0) - X).pow(2).mean().sqrt()) for b in (8, 6, 5, 4, 3, 2)}
    check("fewer bits give a larger error, strictly", all(err_b[a] < err_b[b] for a, b in ((8, 6), (6, 5), (5, 4), (4, 3), (3, 2))), err_b)

# ----------------------------------------------------------------------------------------------------------- plain torch
qn = lb.torch_fake_quant(X, "int8_pc")
check("torch fake_quantize_per_channel_affine int8, at most 255 levels per row, error at most one step", levels_per_group(qn, 96) <= 255 and bool(((qn - X).abs() <= X.abs().amax(dim=1, keepdim=True) / 127.0 * 0.5001 + 1e-9).all()))
for spec, rel in (("fp8_e4m3_pc", 0.07), ("fp8_e5m2_pc", 0.13)):
    q = lb.torch_fake_quant(X, spec)
    r = float(((q - X).pow(2).sum() / X.pow(2).sum()).sqrt())
    check(f"torch {spec}. relative rms error below {rel}, one scale per row", r < rel and q.shape == X.shape, r)
if have("torchao"):
    e_ao = float((lb.torchao_fake_quant(X, 8, 0) - X).pow(2).mean().sqrt())
    e_tn = float((qn - X).pow(2).mean().sqrt())
    check("torchao int8 and the torch int8 function agree on the error size within 30 percent", abs(e_ao - e_tn) / e_tn < 0.3, (e_ao, e_tn))

# ----------------------------------------------------------------------------------------------------------- Model Optimizer
if have("modelopt"):
    t = time.time()
    q = lb.modelopt_fake_quant(X, "int8")
    check("modelopt int8 weight only. shape kept, close to the plain torch int8 error", q.shape == X.shape and abs(float((q - X).pow(2).mean().sqrt()) / float((qn - X).pow(2).mean().sqrt()) - 1) < 0.5)
    q = lb.modelopt_fake_quant(X, "int4_b32")
    check("modelopt int4 blocks of 32. at most 16 levels per block", levels_per_group(q, 32) <= 16, levels_per_group(q, 32))
    q = lb.modelopt_fake_quant(X, "int4_b64")
    check("modelopt int4 blocks of 64 on 96 columns works and keeps the shape", q.shape == X.shape and float((q - X).pow(2).mean().sqrt()) > 0)
    q = lb.modelopt_fake_quant(X, "fp8_2d")
    check("modelopt fp8 2d blockwise weight only works, small error", q.shape == X.shape and float(((q - X).pow(2).sum() / X.pow(2).sum()).sqrt()) < 0.1)
    check("modelopt does not change its input", torch.equal(X, X0))
    print(f"modelopt calls took {time.time() - t:.1f}s")

# ----------------------------------------------------------------------------------------------------------- the cases inside quant_sampler
check("33 library cases are registered and each has a gauss control", len(qs.LIB_CASES) == 33 and all("gauss_" + n in qs.NAMED for n in qs.LIB_CASES), len(qs.LIB_CASES))
check("the own cases are unchanged (backend own)", all(qs.NAMED[n].backend == "own" for n in ("int8", "int4g64", "int8e", "int4g64e", "gauss_int4g64", "temp")))
try:
    from transformers import GPT2Config, GPT2LMHeadModel
    have_hf = True
except Exception:
    have_hf = False
    print("SKIP the tests with a GPT-2 model, transformers is not installed")
if have_hf:
    cfg = GPT2Config(vocab_size=200, n_positions=64, n_embd=96, n_layer=2, n_head=3)
    model = GPT2LMHeadModel(cfg).eval()
    state = model.state_dict()
    for name in qs.LIB_CASES:
        c = qs.NAMED[name]
        if c.backend == "torchao" and not have("torchao") or c.backend == "modelopt" and not have("modelopt"):
            continue
        if c.scope != "all":
            continue                                    # a scoped case changes one part only, it has its own test below
        wq = qs.WeightQuantizer(c, seed=0)
        out = dict(wq.wrap(state.items(), tag="test"))
        s = wq.summary()
        changed_blocks = all(not torch.equal(out[k], state[k]) for k in state if qs.is_target(k, False))
        emb_changed = not torch.equal(out["transformer.wte.weight"], state["transformer.wte.weight"])
        ok = changed_blocks and emb_changed == c.embedding and s["max_err_over_step"] is None and s["rms_error"] > 0 and torch.isfinite(torch.cat([out[k].flatten() for k in out])).all()
        check(f"case {name}. every block weight is changed, the token table only for the e cases, finite, summary has rms error", bool(ok), (emb_changed, s["rms_error"]))
        if c.embedding:
            check(f"case {name}. the tied head and the token table stay the same tensor values", torch.equal(out["lm_head.weight"], out["transformer.wte.weight"]))
    # gauss control of a library case has the same error size as the case itself
    for name in ("ao_int4_g64", "tn_int8_pc", "tn_fp8_e4m3_pc"):
        if name.startswith("ao_") and not have("torchao"):
            continue
        a = qs.WeightQuantizer(qs.NAMED[name], seed=1)
        dict(a.wrap(state.items()))
        g = qs.WeightQuantizer(qs.NAMED["gauss_" + name], seed=1)
        dict(g.wrap(state.items()))
        ra, rg = a.summary()["rms_error"], g.summary()["rms_error"]
        check(f"gauss_{name} has the same rms error as {name} within 5 percent", abs(rg / ra - 1) < 0.05, (ra, rg))
    # the same seed and tensor give the same noise, another update seed gives other noise
    g1 = dict(qs.WeightQuantizer(qs.NAMED["gauss_tn_int8_pc"], seed=3).wrap(state.items()))
    g2 = dict(qs.WeightQuantizer(qs.NAMED["gauss_tn_int8_pc"], seed=3).wrap(state.items()))
    g3 = dict(qs.WeightQuantizer(qs.NAMED["gauss_tn_int8_pc"], seed=4).wrap(state.items()))
    k = "transformer.h.0.attn.c_attn.weight"
    check("gauss control. same seed same noise, other seed other noise", torch.equal(g1[k], g2[k]) and not torch.equal(g1[k], g3[k]))

# the scope of a case. only the token table, only the MLP, only the attention
if have_hf and have("torchao"):
    for name, which in (("ao_int3_g32_emb", "emb"), ("ao_int3_g32_mlp", "mlp"), ("ao_int3_g32_attn", "attn")):
        out = dict(qs.WeightQuantizer(qs.NAMED[name], seed=0).wrap(state.items()))
        changed = {k for k in state if not torch.equal(out[k], state[k])}
        if which == "emb":
            ok = changed == {"transformer.wte.weight", "lm_head.weight"}
        elif which == "mlp":
            ok = bool(changed) and all(".mlp." in k for k in changed) and any("c_fc" in k for k in changed)
        else:
            ok = bool(changed) and all(".attn." in k for k in changed)
        check(f"scope {which} ({name}). only the tensors of that part change", ok, sorted(changed)[:4])

# cases found by the review of 2026-12-04. a tied pair as two tensors, other dtypes, zero rows, NaN, gauss with a scope
if have_hf:
    wte = state["transformer.wte.weight"]
    cfg_e = qs.get_config("int8e")
    wq = qs.WeightQuantizer(cfg_e, seed=0)
    out = dict(wq.wrap([("transformer.wte.weight", wte), ("lm_head.weight", wte.clone())]))
    check("a tied pair that arrives as two separate tensors with equal values is changed and counted once", wq.summary()["tensors_changed"] == 1 and torch.equal(out["transformer.wte.weight"], out["lm_head.weight"]), wq.summary()["tensors_changed"])
    wq = qs.WeightQuantizer(cfg_e, seed=0)
    out = dict(wq.wrap([("transformer.wte.weight", wte), ("lm_head.weight", wte + 0.01)]))
    check("two embedding tensors with different values are not merged", wq.summary()["tensors_changed"] == 2 and not torch.equal(out["transformer.wte.weight"], out["lm_head.weight"]))
    n = "transformer.h.0.attn.c_attn.weight"
    base = torch.randn(96, 288) * 0.05
    for case in ("tn_int8_pc", "tn_fp8_e4m3_pc", "ao_int4_g32"):
        if case.startswith("ao_") and not have("torchao"):
            continue
        for dt in (torch.float16, torch.bfloat16):
            w = base.to(dt)
            q = qs.quantize_weight(w, n, qs.NAMED[case])
            check(f"{case} keeps dtype {str(dt).split('.')[-1]} and shape, finite", q.dtype == dt and q.shape == w.shape and bool(torch.isfinite(q.float()).all()))
        z = base.clone()
        z[:, 5] = 0.0                                   # one all-zero output channel (the weight is [in, out], so a column here)
        z[7, :] = 0.0
        qz = qs.quantize_weight(z, n, qs.NAMED[case])
        check(f"{case} keeps all-zero rows and columns at zero without NaN", bool(torch.isfinite(qz).all()) and float(qz[:, 5].abs().max()) == 0.0 and float(qz[7, :].abs().max()) == 0.0)
        bad = base.clone()
        bad[0, 0] = float("nan")
        try:
            qs.quantize_weight(bad, n, qs.NAMED[case])
            check(f"{case} refuses a NaN weight", False)
        except ValueError:
            check(f"{case} refuses a NaN weight", True)
    if have("torchao"):
        a_ = qs.WeightQuantizer(qs.NAMED["ao_int3_g32_emb"], seed=1)
        dict(a_.wrap(state.items()))
        g_ = qs.WeightQuantizer(qs.NAMED["gauss_ao_int3_g32_emb"], seed=1)
        outg = dict(g_.wrap(state.items()))
        changed_g = {k for k in state if not torch.equal(outg[k], state[k])}
        check("gauss control with scope emb changes only the token table and the head, with the error size of the case", changed_g == {"transformer.wte.weight", "lm_head.weight"}
              and abs(g_.summary()["rms_error"] / a_.summary()["rms_error"] - 1) < 0.05, (sorted(changed_g), a_.summary()["rms_error"], g_.summary()["rms_error"]))

print()
print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
