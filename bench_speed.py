"""Speed and memory of the noisy sampler against the clean model, every number as mean and standard deviation over repeated runs.

What is timed, for the clean model and for every case (a library case, or its gauss_ control)
  gen_tok_s     generation speed of the sampler model in tokens per second. A batch of random prompts (speed does not depend on the token values), a fixed number of new tokens
                (the end token is switched off), the KV cache on, fp16, torch.cuda.synchronize() around the timer. Weights are fake quantized and stored in fp16,
                so this number is expected to be the same for every case. The benchmark measures it to show that, not to assume it.
  sync_ms       the cost of making the sampler weights once, the work that the hook does at every weight sync (quant_sampler.fake_quant_state_dict on the clean
                fp32 weights, then load_state_dict). This is the only extra cost of the method. For the clean model it is the load of the same weights without quantization.
  peak_vram_gb  torch.cuda.max_memory_allocated() during the generation of that case (the highest value over the repeats, memory is not random)
  vram_reserved_gb  torch.cuda.max_memory_reserved(), what the caching allocator keeps

Run (needs a GPU for real numbers, --device cpu works for a check of the script only)
  python bench_speed.py --model DIR --out DIR [--cases ao_int3_pc_emb,ao_int2_g32_attn,ao_int2_g32_mlp] [--gauss] [--repeats 10] [--warmup 3]
         [--batch 240] [--prompt-len 300] [--new-tokens 32] [--device cuda] [--seed 0]
Writes bench_speed.csv (one row per repeat), bench_speed.json, bench_speed.md (the table, mean ± std) and bench_speed_log.txt into --out.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEFAULT_CASES = "ao_int3_pc_emb,ao_int2_g32_attn,ao_int2_g32_mlp"


def mean_std(values):
    """Mean and the sample standard deviation (n - 1). The std of one value is 0.0 and is reported as it is, run more repeats."""
    v = [float(x) for x in values]
    assert v, "FAILED no values"
    m = sum(v) / len(v)
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, s


def fmt(m, s, digits=2):
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def time_call(fn, sync=None):
    """Seconds of one call of fn. sync is called before the timer starts and before it stops (torch.cuda.synchronize on a GPU)."""
    if sync:
        sync()
    t0 = time.perf_counter()
    out = fn()
    if sync:
        sync()
    return time.perf_counter() - t0, out


def time_sync_cost(state, cfg, seed, load_fn=None, sync=None, keep8_k=6):
    """Milliseconds to make the sampler weights once. state is the clean state dict. cfg is a QConfig or None (the clean model, no quantization).
    load_fn(new_state) loads the result into a model, it is part of the time. Returns (ms of the quantization, ms of the load)."""
    import quant_sampler as qs
    if cfg is None:
        new_state, q_s = dict(state), 0.0
    else:
        q_s, new_state = time_call(lambda: qs.fake_quant_state_dict(state, cfg, seed, keep8_k), sync)
    l_s = time_call(lambda: load_fn(new_state), sync)[0] if load_fn else 0.0
    return 1000.0 * q_s, 1000.0 * l_s


def summarize(rows, keys):
    """rows is a list of dicts of one case. Returns {key: (mean, std)}. The VRAM keys take the maximum, because a peak is not an average."""
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = (max(vals), 0.0) if k.startswith(("peak_", "vram_")) else mean_std(vals)
    return out


def table_md(summary, meta):
    lines = [f"Device {meta['device']} ({meta['gpu']}), torch {meta['torch']}, batch {meta['batch']}, prompt {meta['prompt_len']} tokens, {meta['new_tokens']} new tokens, "
             f"{meta['repeats']} repeats after {meta['warmup']} warm-up runs. Every value is mean ± std.", "",
             "| case | generation (tokens/s) | quantize at a weight sync (ms) | load (ms) | peak VRAM (GB) | VRAM reserved (GB) |", "|---|---|---|---|---|---|"]
    for case, s in summary.items():
        lines.append(f"| {case} | {fmt(*s['gen_tok_s'], 0)} | {fmt(*s['quant_ms'], 1)} | {fmt(*s['load_ms'], 1)} | {s['peak_vram_gb'][0]:.2f} | {s['vram_reserved_gb'][0]:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--gauss", action="store_true", help="also time the gauss_ control of every case")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--batch", type=int, default=240, help="prompts per generation, 240 is the elements of one game step of the study (8 maps x 10 games x 3 agents)")
    ap.add_argument("--prompt-len", type=int, default=300)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep8-k", type=int, default=6)
    a = ap.parse_args()
    assert a.repeats >= 2, "FAILED --repeats must be at least 2, a standard deviation needs two values"

    import torch
    from transformers import GPT2LMHeadModel
    import quant_sampler as qs

    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "bench_speed_log.txt"), "w", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    on_gpu = a.device.startswith("cuda")
    if on_gpu:
        assert torch.cuda.is_available(), "FAILED --device cuda but no GPU is visible (check CUDA_VISIBLE_DEVICES)"
    sync = torch.cuda.synchronize if on_gpu else None
    gpu = torch.cuda.get_device_name(0) if on_gpu else "cpu"
    cases = [c.strip() for c in a.cases.split(",") if c.strip()]
    if a.gauss:
        cases += ["gauss_" + c for c in cases]
    for c in cases:
        assert c in qs.NAMED, f"FAILED unknown case {c!r}, choose from quant_sampler.NAMED"
    names = ["clean"] + cases
    log(f"device {a.device} ({gpu}) | torch {torch.__version__} | cases {names} | {a.repeats} repeats, {a.warmup} warm-up | batch {a.batch}, prompt {a.prompt_len}, new tokens {a.new_tokens}")

    try:
        base = GPT2LMHeadModel.from_pretrained(a.model, dtype=torch.float32)
    except TypeError:
        base = GPT2LMHeadModel.from_pretrained(a.model, torch_dtype=torch.float32)
    base = base.eval().to(a.device)
    n_params = sum(p.numel() for p in base.parameters())
    clean_state = {k: v.clone() for k, v in base.state_dict().items()}
    vocab = base.config.vocab_size
    log(f"model {a.model}, {n_params:,} parameters, vocab {vocab}")

    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    prompts = torch.randint(0, vocab - 1, (a.batch, a.prompt_len), generator=gen).to(a.device)      # ids below the end token, so no prompt holds it

    def generate(model):
        with torch.no_grad():
            return model.generate(prompts, attention_mask=torch.ones_like(prompts), max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, do_sample=True, temperature=1.0,
                                  top_k=0, use_cache=True, pad_token_id=vocab - 1)

    rows_all, summary = [], {}
    keys = ["gen_tok_s", "quant_ms", "load_ms", "peak_vram_gb", "vram_reserved_gb"]
    total_runs = len(names) * (a.warmup + a.repeats)
    done = 0
    t_start = time.time()
    for name in names:
        cfg = None if name == "clean" else qs.get_config(name, a.keep8_k)
        rows = []
        for rep in range(-a.warmup, a.repeats):
            torch.manual_seed(a.seed + 1000 + rep)
            model = GPT2LMHeadModel(base.config).eval().to(a.device)
            q_ms, l_ms = time_sync_cost(clean_state, cfg, a.seed + rep + a.warmup, load_fn=lambda sd, m=model: m.load_state_dict(sd), sync=sync, keep8_k=a.keep8_k)
            model = model.half()
            if on_gpu:
                torch.cuda.reset_peak_memory_stats()
            secs, out = time_call(lambda: generate(model), sync)
            assert out.shape[1] == a.prompt_len + a.new_tokens, f"FAILED generated {out.shape[1] - a.prompt_len} new tokens, expected {a.new_tokens}"
            row = {"case": name, "repeat": rep, "gen_tok_s": a.batch * a.new_tokens / secs, "quant_ms": q_ms, "load_ms": l_ms,
                   "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if on_gpu else 0.0, "vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if on_gpu else 0.0}
            del model, out
            done += 1
            if rep >= 0:
                rows.append(row)
                rows_all.append(row)
            eta = (time.time() - t_start) / done * (total_runs - done)
            log(f"{name:28s} {'warm-up' if rep < 0 else 'repeat ' + str(rep + 1) + '/' + str(a.repeats):10s} {row['gen_tok_s']:9.0f} tok/s  quantize {q_ms:8.1f} ms  load {l_ms:6.1f} ms  "
                f"peak {row['peak_vram_gb']:.2f} GB | {done}/{total_runs} runs, about {eta / 60:.1f} min left")
        summary[name] = summarize(rows, keys)

    with open(os.path.join(a.out, "bench_speed.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case", "repeat"] + keys)
        w.writeheader()
        w.writerows(rows_all)
    meta = {"device": a.device, "gpu": gpu, "torch": torch.__version__, "batch": a.batch, "prompt_len": a.prompt_len, "new_tokens": a.new_tokens, "repeats": a.repeats, "warmup": a.warmup,
            "n_params": n_params, "model": a.model}
    with open(os.path.join(a.out, "bench_speed.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": {c: {k: {"mean": v[0], "std": v[1]} for k, v in s.items()} for c, s in summary.items()}}, f, indent=1)
    md = table_md(summary, meta)
    with open(os.path.join(a.out, "bench_speed.md"), "w", encoding="utf-8") as f:
        f.write(md)
    log("done. Table:\n" + md)


if __name__ == "__main__":
    main()
