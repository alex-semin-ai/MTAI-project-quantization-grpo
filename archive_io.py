"""A compact archive of validation rows (prompt, response, rollout log probs) in one compressed .npz. numpy only.

Write   w = ArchiveWriter("val.npz", response_len=72); w.add(step, row_ids, prompts, responses, logprobs, active); w.close()
Read    a = load_archive("val.npz"); a.prompt(i); a.response(i); a.rollout_lp(i); a.game(i); a.agent(i); a.iter_batches(max_tokens)

The row id is the element index inside the batch. The game of a row is row // 3 and the agent is row % 3.
Prompts and responses are stored without padding, as flat arrays plus offsets.
A game is one pair (step, row // 3). n_games counts the games that have at least one active row.
Self test  python tests/test_archive_io.py
"""
import numpy as np


class ArchiveWriter:
    def __init__(self, path, response_len=72, pad_id=50256, eos_id=50256):
        self.path, self.response_len, self.pad_id, self.eos_id = path, int(response_len), int(pad_id), int(eos_id)
        self._step, self._row, self._active = [], [], []
        self._p, self._r, self._lp = [], [], []
        self._plen, self._rlen = [], []

    def add(self, step, row_ids, prompt_ids, response_ids, rollout_logprobs, active):
        """One batch. prompt_ids and response_ids are lists of lists of ints without padding. rollout_logprobs is a list of lists of floats or None.
        active is one bool per row, False rows are kept but flagged."""
        n = len(row_ids)
        assert len(prompt_ids) == n and len(response_ids) == n and len(active) == n, "all lists of a batch need the same length"
        for i in range(n):
            r = np.asarray(response_ids[i], dtype=np.int64)
            lp = None if rollout_logprobs is None or rollout_logprobs[i] is None else np.asarray(rollout_logprobs[i], dtype=np.float32)
            if lp is not None:
                assert len(lp) == len(r), "a log prob is needed for every response token"
            self._step.append(int(step))
            self._row.append(int(row_ids[i]))
            self._active.append(bool(active[i]))
            self._p.append(np.asarray(prompt_ids[i], dtype=np.int64))
            self._r.append(r)
            self._lp.append(lp if lp is not None else np.full(len(r), np.nan, dtype=np.float32))
            self._plen.append(len(self._p[-1]))
            self._rlen.append(len(r))

    def __len__(self):
        return len(self._step)

    def close(self):
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)      # noqa: E731
        poff = np.concatenate([[0], np.cumsum(self._plen)]).astype(np.int64)
        roff = np.concatenate([[0], np.cumsum(self._rlen)]).astype(np.int64)
        np.savez_compressed(self.path, prompt_flat=cat(self._p, np.int32), prompt_off=poff, resp_flat=cat(self._r, np.int32), resp_off=roff,
                            lp_flat=cat(self._lp, np.float32), step=np.asarray(self._step, np.int64), row=np.asarray(self._row, np.int64),
                            active=np.asarray(self._active, bool),
                            meta=np.asarray([self.response_len, self.pad_id, self.eos_id], np.int64))


class Archive:
    def __init__(self, prompt_flat, prompt_off, resp_flat, resp_off, lp_flat, step, row, active, response_len=72, pad_id=50256, eos_id=50256):
        self.prompt_flat, self.prompt_off, self.resp_flat, self.resp_off, self.lp_flat = prompt_flat, prompt_off, resp_flat, resp_off, lp_flat
        self.step, self.row, self.active = step, row, active
        self.response_len, self.pad_id, self.eos_id = int(response_len), int(pad_id), int(eos_id)

    @property
    def n(self):
        return len(self.step)

    def prompt(self, i):
        return self.prompt_flat[self.prompt_off[i]:self.prompt_off[i + 1]]

    def response(self, i):
        return self.resp_flat[self.resp_off[i]:self.resp_off[i + 1]]

    def rollout_lp(self, i):
        """Stored log probs of the response tokens (NaN where they were not recorded)."""
        return self.lp_flat[self.resp_off[i]:self.resp_off[i + 1]]

    def game(self, i):
        return int(self.row[i]) // 3

    def agent(self, i):
        return int(self.row[i]) % 3

    @property
    def n_games(self):
        keys = {(int(s), int(r) // 3) for s, r, a in zip(self.step, self.row, self.active) if a}
        return len(keys)

    def lengths(self):
        return (np.diff(self.prompt_off) + np.diff(self.resp_off)).astype(np.int64)

    def iter_batches(self, max_tokens, only_active=True, subset=None):
        """Lists of row indices, sorted by total length, so a padded batch (rows x longest row) has at most max_tokens tokens (at least one row).
        subset is an optional list of row indices to use instead of all rows (the active filter still applies)."""
        idx = [i for i in (range(self.n) if subset is None else subset) if (self.active[i] or not only_active)]
        L = self.lengths()
        idx.sort(key=lambda i: (L[i], i))
        batch, longest = [], 0
        for i in idx:
            longest_new = max(longest, int(L[i]))
            if batch and longest_new * (len(batch) + 1) > max_tokens:
                yield batch
                batch, longest_new = [], int(L[i])
            batch.append(i)
            longest = longest_new
        if batch:
            yield batch


def load_archive(path):
    z = np.load(path, allow_pickle=False)
    meta = z["meta"]
    return Archive(z["prompt_flat"], z["prompt_off"], z["resp_flat"], z["resp_off"], z["lp_flat"], z["step"], z["row"], z["active"],
                   int(meta[0]), int(meta[1]), int(meta[2]))


def from_rows(prompts, responses, rollout_lps=None, steps=None, rows=None, active=None, response_len=72, pad_id=50256, eos_id=50256):
    """An Archive object in memory, for tests. rows default to 0, 1, 2, ... and steps to 0."""
    n = len(prompts)
    po = np.concatenate([[0], np.cumsum([len(p) for p in prompts])]).astype(np.int64)
    ro = np.concatenate([[0], np.cumsum([len(r) for r in responses])]).astype(np.int64)
    if rollout_lps is None:
        lp = np.full(int(ro[-1]), np.nan, np.float32)
    else:
        lp = np.concatenate([np.asarray(x, np.float32) for x in rollout_lps]) if n else np.zeros(0, np.float32)
    flat = lambda xs: np.concatenate([np.asarray(x, np.int32) for x in xs]) if n else np.zeros(0, np.int32)      # noqa: E731
    return Archive(flat(prompts), po, flat(responses), ro, lp, np.asarray(steps if steps is not None else [0] * n, np.int64),
                   np.asarray(rows if rows is not None else list(range(n)), np.int64), np.asarray(active if active is not None else [True] * n, bool),
                   response_len, pad_id, eos_id)
