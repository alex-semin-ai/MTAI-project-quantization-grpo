"""Tests of quant_sampler.py. CPU only, random small GPT-2 plus the pilot CSV.   python tests/test_quant_sampler.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import ptq_lib as pl  # noqa: E402
import quant_sampler as qs  # noqa: E402

FAILED = []
COUNT = [0]


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        FAILED.append(name)


def tiny_model():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=300, n_embd=96, n_head=3, n_layer=2, n_positions=64, n_ctx=64)).eval()


def main():
    torch.manual_seed(0)
    W_conv_a = torch.randn(96, 288) * 0.05            # [in, out], in = 96 is ragged for groups of 64
    W_conv_b = torch.randn(384, 96) * 0.05            # in = 384, no ragged group
    W_wte = torch.randn(500, 96) * 0.1                # [V, d], d = 96 is ragged
    N_conv, N_wte = "transformer.h.0.mlp.c_fc.weight", "transformer.wte.weight"

    # ragged groups and zero padding, compared with an explicit loop over the exact slices
    x = torch.randn(7, 96)
    q, step = qs._quant_2d(x, 4, 64)
    ref = torch.zeros_like(x)
    for lo, hi in ((0, 64), (64, 96)):
        sl = x[:, lo:hi]
        s, z, qmin, qmax = pl.calc_qparams(sl.amin(1, keepdim=True), sl.amax(1, keepdim=True), 4, True)
        ref[:, lo:hi] = pl.fake_quant(sl, s, z, qmin, qmax)
    check("ragged last group equals exact per-slice quantization (zero padding does not change the scale)", torch.equal(q, ref), f"max diff {float((q - ref).abs().max())}")
    check("qrange 4 bit symmetric is -7..7", pl.qrange(4, True) == (-7, 7))

    for label, w, name in (("conv ragged", W_conv_a, N_conv), ("conv multiple of 64", W_conv_b, N_conv), ("wte ragged", W_wte, N_wte)):
        for cname in ("int8", "int4g64"):
            cfg = qs.get_config(cname)
            cfg = qs.QConfig(**{**cfg.__dict__, "embedding": True})
            o1 = qs.quantize_weight(w, name, cfg)
            o2 = qs.quantize_weight(o1, name, cfg)
            rel = float((o1 - o2).abs().max() / o1.abs().max())
            check(f"idempotent {cname} {label}", rel <= 1e-7, f"rel {rel:.2e}")
            check(f"shape and dtype kept {cname} {label}", o1.shape == w.shape and o1.dtype == w.dtype)
            _, ratio, _ = qs._quant_stats(w, name, cfg)
            check(f"error at most half a step {cname} {label}", ratio <= 0.5 + 1e-4, f"max err/step {ratio:.4f}")
            # distinct values per channel (int8) or per group (int4)
            xv = o1 if label.startswith("wte") else o1.t()
            if cname == "int8":
                mx = max(len(torch.unique(r)) for r in xv)
                check(f"at most 2^8 values per channel {label}", mx <= 256, mx)
            else:
                mx = max(len(torch.unique(r[a:a + 64])) for r in xv for a in range(0, xv.shape[1], 64))
                check(f"at most 2^4 values per group {label}", mx <= 16, mx)

    # INT8 per channel equals ptq_lib on the transposed copy
    cfg8 = qs.get_config("int8")
    o = qs.quantize_weight(W_conv_a, N_conv, cfg8)
    ref = pl.quant_weight(W_conv_a.t().contiguous(), 8, symmetric=True, per_channel=True).t()
    check("INT8 per channel equals ptq_lib.quant_weight on the transposed copy (Conv1D)", torch.equal(o, ref))
    ow = qs.quantize_weight(W_wte, N_wte, qs.get_config("int8e"))
    check("INT8 per row of the token table equals ptq_lib.quant_weight", torch.equal(ow, pl.quant_weight(W_wte, 8, True, True)))
    check("float16 input keeps its dtype", qs.quantize_weight(W_conv_a.half(), N_conv, cfg8).dtype == torch.float16)

    # classification of names
    t = qs.is_target
    ok = all(t(p + "transformer.h.3.attn.c_attn.weight") and t(p + "transformer.h.0.attn.c_proj.weight") and t(p + "transformer.h.5.mlp.c_fc.weight")
             and t(p + "transformer.h.5.mlp.c_proj.weight") for p in ("", "model.", "_fsdp_wrapped_module.", "module.model."))
    check("block weights are targets with and without prefix", ok)
    bad = ["transformer.h.0.attn.c_attn.bias", "transformer.h.0.ln_1.weight", "transformer.h.0.ln_2.bias", "transformer.ln_f.weight", "transformer.wpe.weight",
           "model.transformer.wpe.weight", "transformer.h.0.mlp.c_fc.bias", "transformer.h.0.attn.bias"]
    check("biases, layer norms and wpe are never targets", not any(t(n, True) for n in bad))
    check("embedding flag", not t("transformer.wte.weight") and not t("lm_head.weight") and t("transformer.wte.weight", True) and t("model.lm_head.weight", True))

    # tiny HF model
    m = tiny_model()
    sd = m.state_dict()
    ids = torch.randint(0, 300, (2, 20))
    with torch.no_grad():
        base = m(ids).logits
    off = qs.fake_quant_state_dict(sd, qs.get_config("off"))
    check("mode off returns the very same tensors", all(off[k] is sd[k] for k in sd))
    m2 = tiny_model()
    m2.load_state_dict(off)
    with torch.no_grad():
        check("mode off gives bit-identical logits", torch.equal(m2(ids).logits, base))
    for cname in ("int8", "int4g64", "int8e", "int4g64e", "int4g64m"):
        cfg = qs.get_config(cname, keep8_k=3)
        out = qs.fake_quant_state_dict(sd, cfg, seed=1)
        changed = {k for k in sd if not torch.equal(out[k], sd[k])}
        emb = {"transformer.wte.weight", "lm_head.weight"} & set(sd)
        if cfg.embedding:
            check(f"{cname} changes the token table", emb <= changed)
        else:
            check(f"{cname} leaves the token table alone", not (emb & changed))
        non_target = [k for k in sd if not qs.is_target(k, True)]
        check(f"{cname} leaves biases, layer norms, wpe untouched", all(out[k] is sd[k] for k in non_target))
        check(f"{cname} changes block weights", all(k in changed for k in sd if qs.is_target(k, False)))
    mixed = qs.get_config("int4g64m", 3)
    check("int4g64m keeps 3 block tensors at 8 bits, no embeddings in keep8", len(mixed.keep8) == 3 and all("wte" not in n and "lm_head" not in n for n in mixed.keep8), mixed.keep8)
    k8 = mixed.keep8[0]
    full4 = qs.quantize_weight(sd["transformer.h.0.mlp.c_fc.weight"], "transformer.h.0.mlp.c_fc.weight", qs.get_config("int4g64"))
    kept = qs.quantize_weight(sd["transformer.h.0.mlp.c_fc.weight"], "transformer.h.0.mlp.c_fc.weight", qs.QConfig("x", "quant", 4, 64, keep8=("transformer.h.0.mlp.c_fc.weight",)))
    e4, e8 = float((full4 - sd["transformer.h.0.mlp.c_fc.weight"]).abs().mean()), float((kept - sd["transformer.h.0.mlp.c_fc.weight"]).abs().mean())
    check("a keep8 tensor is quantized with 8 bits (smaller error)", e8 < e4 / 4, f"{e8:.2e} vs {e4:.2e}")

    # pilot ranking
    rank = qs.load_pilot_ranking(os.path.join(ROOT, "pilot", "5m_sensitivity_W4.csv"))
    check("pilot ranking starts with the tied table, then blocks.0.c_fc", rank[0] == "transformer.wte.weight" and rank[1] == "transformer.h.0.mlp.c_fc.weight", rank[:3])
    check("pilot ranking has 25 unique HF names (24 block tensors and the table)", len(rank) == 25 and len(set(rank)) == 25, len(rank))
    check("name mapping", qs.pilot_to_hf("blocks.2.attn_proj") == "transformer.h.2.attn.c_proj.weight" and qs.pilot_to_hf("lm_head") == "transformer.wte.weight")
    check("default K is 6", len(qs.get_config("int4g64m").keep8) == 6)

    # gauss
    big = torch.randn(512, 1024) * 0.05
    nm = "transformer.h.1.mlp.c_fc.weight"
    for qn in ("int8", "int4g64"):
        gc = qs.get_config("gauss_" + qn)
        rms_q = float((qs.quantize_weight(big, nm, qs.get_config(qn)) - big).pow(2).mean().sqrt())
        a = qs.quantize_weight(big, nm, gc, qs.make_generator(5, nm))
        b = qs.quantize_weight(big, nm, gc, qs.make_generator(5, nm))
        c = qs.quantize_weight(big, nm, gc, qs.make_generator(6, nm))
        rms_g = float((a - big).pow(2).mean().sqrt())
        check(f"gauss_{qn} RMS matches the quantization error within 5 percent", abs(rms_g / rms_q - 1) < 0.05, f"{rms_g:.3e} vs {rms_q:.3e}")
        check(f"gauss_{qn} same seed same noise, other seed other noise", torch.equal(a, b) and not torch.equal(a, c))
    gcfg = qs.get_config("gauss_int8")
    check("gauss without embedding flag leaves the table alone", qs.quantize_weight(W_wte, N_wte, gcfg, qs.make_generator(0, N_wte)) is W_wte)
    g_emb = qs.get_config("gauss_int8e")
    check("tied head gets the same noise as the table", torch.equal(qs.quantize_weight(W_wte, "lm_head.weight", g_emb, qs.make_generator(3, "lm_head.weight")),
                                                                   qs.quantize_weight(W_wte, N_wte, g_emb, qs.make_generator(3, N_wte))))
    check("seed ignores the wrapper prefix", torch.equal(qs.quantize_weight(big, nm, gcfg, qs.make_generator(5, nm)), qs.quantize_weight(big, "model." + nm, gcfg, qs.make_generator(5, "model." + nm))))

    # WeightQuantizer
    for cname in ("int4g64", "gauss_int4g64", "gauss_int4g64e"):
        cfg = qs.get_config(cname)
        a = dict(qs.WeightQuantizer(cfg, seed=9).wrap(sd.items()))
        b = dict(qs.WeightQuantizer(cfg, seed=9).wrap(reversed(list(sd.items()))))
        check(f"two independent quantizers give identical output, any order ({cname})", all(torch.equal(a[k], b[k]) for k in sd))
    c1 = dict(qs.WeightQuantizer(qs.get_config("gauss_int4g64"), seed=1).wrap(sd.items()))
    c2 = dict(qs.WeightQuantizer(qs.get_config("gauss_int4g64"), seed=2).wrap(sd.items()))
    check("another seed gives other noise", not torch.equal(c1["transformer.h.0.mlp.c_fc.weight"], c2["transformer.h.0.mlp.c_fc.weight"]))
    logs = []
    wq = qs.WeightQuantizer(qs.get_config("int4g64"), seed=0, log=logs.append)
    gen = (kv for kv in list(sd.items()))               # a one pass generator
    got = wq.wrap(gen, tag="step 7")
    check("wrap is a generator", hasattr(got, "__next__"))
    first = next(got)
    check("tensors arrive one by one, no list built up front", isinstance(first, tuple) and not logs)
    rest = list(got)
    check("log called once at the end with a summary", len(logs) == 1 and logs[0]["tag"] == "step 7" and logs[0]["config"] == "int4g64")
    s = wq.summary()
    n_expected = sum(v.numel() for k, v in sd.items() if qs.is_target(k, False))
    check("summary counts", s["tensors_changed"] == 4 * 2 and s["weights_changed"] == n_expected and s["rms_error"] > 0 and 0 < s["max_err_over_step"] <= 0.5001 and s["rel_error"] > 0,
          {k: s[k] for k in ("tensors_changed", "weights_changed", "rms_error", "max_err_over_step", "rel_error")})
    offq = qs.WeightQuantizer(qs.get_config("off"))
    objs = list(offq.wrap(sd.items()))
    check("off passes the same objects and summary says 0 changed", all(o[1] is sd[o[0]] for o in objs) and offq.summary()["tensors_changed"] == 0)
    tq = qs.WeightQuantizer(qs.get_config("temp"))
    check("temp changes no weights", all(o[1] is sd[o[0]] for o in tq.wrap(sd.items())))

    # review additions
    tied_sd = dict(sd)
    tied_sd["lm_head.weight"] = sd["transformer.wte.weight"]
    wq2 = qs.WeightQuantizer(qs.get_config("int8e"))
    o2 = dict(wq2.wrap(tied_sd.items()))
    check("tied table and head are counted once and give the same object", wq2.summary()["tensors_changed"] == 9 and o2["lm_head.weight"] is o2["transformer.wte.weight"], wq2.summary()["tensors_changed"])
    try:
        list(qs.WeightQuantizer(qs.get_config("int8")).wrap([("foo.weight", torch.randn(4, 4))]))
        check("a stream without targets raises for quant", False)
    except RuntimeError:
        check("a stream without targets raises for quant", True)
    check("off with no targets does not raise", list(qs.WeightQuantizer(qs.get_config("off")).wrap([("foo.weight", torch.randn(4, 4))])) != [])
    bad = W_conv_a.clone()
    bad[0, 0] = float("nan")
    try:
        qs.quantize_weight(bad, N_conv, qs.get_config("int8"))
        check("NaN input is refused", False)
    except ValueError:
        check("NaN input is refused", True)
    gq = qs.WeightQuantizer(qs.get_config("gauss_int8"))
    list(gq.wrap(sd.items()))
    check("gauss summary has null max_err_over_step", gq.summary()["max_err_over_step"] is None)
    bf = W_conv_a.bfloat16()
    _, ratio_bf, _ = qs._quant_stats(bf, N_conv, qs.get_config("int8"))
    check("max err over step is measured after the cast to bf16 (may exceed 0.5 a little)", 0.4 < ratio_bf < 1.5, ratio_bf)

    # env, seeds
    e = qs.config_from_env({})
    check("env defaults", e.cfg.name == "off" and e.seed == 0 and e.keep8_k == 6 and e.log_path is None)
    e = qs.config_from_env({"QSAMPLER": "int4g64m", "QSAMPLER_SEED": "5", "QSAMPLER_KEEP8_K": "4", "QSAMPLER_LOG": "x.jsonl"})
    check("env values", e.cfg.name == "int4g64m" and e.seed == 5 and len(e.cfg.keep8) == 4 and e.log_path == "x.jsonl")
    check("update_seed is stable and differs per update", qs.update_seed(1, 3) == qs.update_seed(1, 3) and qs.update_seed(1, 3) != qs.update_seed(1, 4) and qs.update_seed(1, 3) != qs.update_seed(2, 3))
    try:
        qs.get_config("nonsense")
        check("unknown config raises", False)
    except ValueError:
        check("unknown config raises", True)
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "q.jsonl")
    lg = qs.jsonl_logger(p)
    list(qs.WeightQuantizer(qs.get_config("int8"), log=lg).wrap(sd.items()))
    check("jsonl logger writes a line", len(open(p).read().strip().splitlines()) == 1)

    print(f"\n{COUNT[0] - len(FAILED)} passed, {len(FAILED)} failed of {COUNT[0]}")
    if FAILED:
        print("FAILED:", FAILED)
        sys.exit(1)


if __name__ == "__main__":
    main()
