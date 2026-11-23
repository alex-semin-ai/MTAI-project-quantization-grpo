"""Tests of archive_io.py.   python tests/test_archive_io.py"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import archive_io as aio  # noqa: E402

FAILED = []
COUNT = [0]


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        FAILED.append(name)


def main():
    rng = np.random.RandomState(0)
    path = os.path.join(tempfile.mkdtemp(), "a.npz")
    w = aio.ArchiveWriter(path, response_len=10, pad_id=7, eos_id=9)
    P, R, LP, ACT = [], [], [], []
    for step in (0, 5):
        n = 6
        prompts = [rng.randint(0, 50, rng.randint(3, 20)).tolist() for _ in range(n)]
        resps = [rng.randint(0, 50, rng.randint(1, 10)).tolist() for _ in range(n)]
        lps = [rng.randn(len(r)).tolist() for r in resps]
        act = [True, True, False, True, True, True]
        w.add(step, list(range(n)), prompts, resps, lps, act)
        P += prompts; R += resps; LP += lps; ACT += act
    w.add(9, [0], [[1, 2]], [[3]], None, [True])             # a row without log probs
    P.append([1, 2]); R.append([3]); LP.append([float("nan")]); ACT.append(True)
    w.close()
    a = aio.load_archive(path)
    check("row count", a.n == 13 and len(w) == 13, a.n)
    check("meta kept", (a.response_len, a.pad_id, a.eos_id) == (10, 7, 9))
    check("prompts round trip", all(a.prompt(i).tolist() == P[i] for i in range(a.n)))
    check("responses round trip", all(a.response(i).tolist() == R[i] for i in range(a.n)))
    check("log probs round trip (float32)", all(np.allclose(a.rollout_lp(i), np.asarray(LP[i], np.float32), equal_nan=True) for i in range(a.n)))
    check("missing log probs are NaN", np.isnan(a.rollout_lp(12)).all())
    check("step, row, active", a.step.tolist() == [0] * 6 + [5] * 6 + [9] and a.row[:6].tolist() == list(range(6)) and a.active.tolist() == ACT)
    check("game and agent", a.game(5) == 1 and a.agent(5) == 2 and a.game(4) == 1 and a.agent(3) == 0)
    check("n_games counts (step, game) pairs with an active row", a.n_games == 5, a.n_games)
    seen = [i for b in a.iter_batches(200) for i in b]
    check("iter_batches skips inactive rows and covers every active row once", sorted(seen) == [i for i in range(a.n) if ACT[i]])
    seen_all = [i for b in a.iter_batches(200, only_active=False) for i in b]
    check("only_active False keeps flagged rows", sorted(seen_all) == list(range(a.n)))
    L = a.lengths()
    ok = True
    for b in a.iter_batches(60):
        ok &= len(b) == 1 or max(L[i] for i in b) * len(b) <= 60
        ok &= list(L[b]) == sorted(L[b])
    check("batches respect max_tokens and are sorted by length", ok)
    allb = list(a.iter_batches(10 ** 6))
    check("a big budget gives one batch", len(allb) == 1)
    sub = [i for b in a.iter_batches(10 ** 6, subset=[0, 1, 2, 3]) for i in b]
    check("subset", sorted(sub) == [0, 1, 3])
    b = aio.from_rows([[1, 2], [3]], [[4, 5, 6], [7]], rows=[3, 4])
    check("from_rows", b.n == 2 and b.prompt(0).tolist() == [1, 2] and b.response(1).tolist() == [7] and b.game(0) == 1 and b.agent(1) == 1 and b.active.all())
    print(f"\n{COUNT[0] - len(FAILED)} passed, {len(FAILED)} failed of {COUNT[0]}")
    if FAILED:
        print("FAILED:", FAILED)
        sys.exit(1)


if __name__ == "__main__":
    main()
