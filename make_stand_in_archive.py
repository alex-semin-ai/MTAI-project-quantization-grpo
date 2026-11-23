"""Builds a STAND-IN validation archive from the PTQ homework SFT rows, so measure_noise.py can run before the first real validation run.

The responses are the teacher answers of the SFT data, not sampler outputs. Do not use the numbers as a baseline.
Tokenization is the one of ptq_lib (prompt + newline as prompt, answer + end token as response). Row ids are 0, 1, 2, ...,
so row // 3 is a pseudo game and row % 3 a pseudo agent.

Run  python make_stand_in_archive.py --split test --max-rows 4000 --out stand_in_test_4000.npz
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ptq_lib as pl  # noqa: E402
import archive_io as aio  # noqa: E402

DATA = os.path.join(HERE, "..", "ptq_homework", "kaggle_upload", "data")
MODEL = os.path.join(HERE, "..", "artifacts", "models", "gpt2_5m_start")


def build(split, max_rows, out, model_dir=MODEL, data_dir=DATA, seed=0):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    rows = pl.read_jsonl(os.path.join(data_dir, f"{split}.jsonl"), n=max_rows, seed=seed)
    tr = pl.tokenize_rows(rows, tok)
    w = aio.ArchiveWriter(out, response_len=72, pad_id=tok.eos_token_id, eos_id=tok.eos_token_id)
    for i, r in enumerate(tr):
        w.add(0, [i], [r["p"].tolist()], [r["a"].tolist()], None, [True])
    w.close()
    return len(rows), len(tr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-rows", type=int, default=4000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, f"stand_in_{a.split}_{a.max_rows}.npz")
    if not os.path.basename(out).startswith("stand_in_"):
        sys.exit("the file name must start with stand_in_ so nobody mistakes it for real sampler outputs")
    n_in, n_out = build(a.split, a.max_rows, out, a.model)
    print(f"stand-in archive {out}. {n_in} rows read, {n_out} kept. These are teacher answers, not sampler outputs.")
