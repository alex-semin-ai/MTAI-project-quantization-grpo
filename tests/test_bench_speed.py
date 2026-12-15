"""Checks of bench_speed.py that run on a CPU without transformers: the statistics, the table and the timing of the weight sync on a small GPT-2 shaped state dict.
Run  python tests/test_bench_speed.py   The real speed numbers need a GPU, see bench_speed.py."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402
import bench_speed as bs  # noqa: E402
import quant_sampler as qs  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ((" " + str(detail)) if detail and not ok else ""))
    if not ok:
        fails.append(name)


# statistics
m, s = bs.mean_std([1.0, 2.0, 3.0, 4.0])
check("mean of 1..4 is 2.5", abs(m - 2.5) < 1e-12, m)
check("sample std of 1..4 is sqrt(5/3), the n - 1 version", abs(s - math.sqrt(5 / 3)) < 1e-12, s)
check("std of one value is 0", bs.mean_std([7.0]) == (7.0, 0.0))
check("format mean ± std", bs.fmt(2.5, 0.125, 2) == "2.50 ± 0.12" or bs.fmt(2.5, 0.125, 2) == "2.50 ± 0.13", bs.fmt(2.5, 0.125, 2))
sm = bs.summarize([{"a": 1.0, "peak_vram_gb": 3.0}, {"a": 3.0, "peak_vram_gb": 5.0}], ["a", "peak_vram_gb"])
check("summarize takes mean for speed and the maximum for a peak", sm["a"][0] == 2.0 and sm["peak_vram_gb"] == (5.0, 0.0), sm)

# timing of one call
calls = []
secs, out = bs.time_call(lambda: 42, sync=lambda: calls.append(1))
check("time_call returns the result and calls sync twice", out == 42 and len(calls) == 2 and secs >= 0)

# the weight sync on a small GPT-2 shaped state dict (an own backend case, so no library is needed)
torch.manual_seed(0)
n, v = 64, 200
state = {"transformer.wte.weight": torch.randn(v, n), "transformer.wpe.weight": torch.randn(32, n), "lm_head.weight": torch.randn(v, n)}
for i in range(2):
    p = f"transformer.h.{i}."
    state[p + "attn.c_attn.weight"] = torch.randn(n, 3 * n)
    state[p + "attn.c_proj.weight"] = torch.randn(n, n)
    state[p + "mlp.c_fc.weight"] = torch.randn(n, 4 * n)
    state[p + "mlp.c_proj.weight"] = torch.randn(4 * n, n)
    state[p + "ln_1.weight"] = torch.ones(n)
loaded = {}
cfg = qs.get_config("int4g64")
q_ms, l_ms = bs.time_sync_cost(state, cfg, 0, load_fn=lambda sd: loaded.update(sd))
check("sync cost of a quantized case is positive and the load ran", q_ms > 0 and l_ms >= 0 and len(loaded) == len(state), (q_ms, l_ms, len(loaded)))
check("the quantized weights differ from the clean ones", not torch.equal(loaded["transformer.h.0.attn.c_attn.weight"], state["transformer.h.0.attn.c_attn.weight"]))
check("a norm weight passes through unchanged", torch.equal(loaded["transformer.h.0.ln_1.weight"], state["transformer.h.0.ln_1.weight"]))
loaded.clear()
q0, l0 = bs.time_sync_cost(state, None, 0, load_fn=lambda sd: loaded.update(sd))
check("the clean model has no quantization time and its weights are equal", q0 == 0.0 and torch.equal(loaded["transformer.wte.weight"], state["transformer.wte.weight"]))

# the table
summary = {"clean": {"gen_tok_s": (1000.0, 10.0), "quant_ms": (0.0, 0.0), "load_ms": (1.5, 0.1), "peak_vram_gb": (2.0, 0.0), "vram_reserved_gb": (2.5, 0.0)}}
meta = {"device": "cuda", "gpu": "V100", "torch": "x", "batch": 240, "prompt_len": 300, "new_tokens": 32, "repeats": 10, "warmup": 3}
md = bs.table_md(summary, meta)
check("table has the mean ± std cells and the header", "1000 ± 10" in md and "| case |" in md and "10 repeats" in md, md)

print("\nALL PASSED" if not fails else "\nFAILED " + str(fails))
sys.exit(1 if fails else 0)
