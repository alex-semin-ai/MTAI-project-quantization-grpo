"""Step 1, offline half. Report of a clean baseline validation run.

Inputs
  --archive  the validation archive of the clean run (archive_io format)
  --model    the HF model folder of the clean model (for the entropy and the tokenizer)
  --stats    stats.csv of the game manager, the line with tag val and update 0 (columns games, mean_stages, win_rate, mean_team_return, mean_steps, stage1_rate .. stage9_rate).
             When the file is missing the game statistics are skipped with a message, nothing is invented.
Reported  success (win_rate, stage9_rate), mean stages and stage rates, mean entropy of the clean model over active response tokens, mean sampled NLL from the stored
          rollout log probs, share of answers at the response limit, mean response length, messages per game (overall and per agent), active rows.
A message is a response that has a line starting with "say ". Messages per game is messages divided by the number of games.

Run  python baseline_report.py --archive FILE.npz --model DIR --stats stats.csv --out DIR [--response-len 72] [--device cpu]
Writes baseline_report.json and baseline_report.md into --out.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archive_io as aio  # noqa: E402
import measure_noise as mn  # noqa: E402


def read_stats(path):
    """The val line of update 0 as a dict of floats, or (None, message)."""
    if not path or not os.path.exists(path):
        return None, f"stats file not found ({path}). Game statistics skipped."
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if str(r.get("tag", "")).strip() == "val" and str(r.get("update", "")).strip() in ("0", "0.0"):
            out = {}
            for k, v in r.items():
                if v is None or str(v).strip() == "":
                    out[k] = float("nan")                      # a blank cell is a missing number
                    continue
                try:
                    out[k] = float(v)
                except (TypeError, ValueError):
                    out[k] = v
            return out, ""
    return None, f"no line with tag val and update 0 in {path}. Game statistics skipped."


def has_message(text):
    return any(line.startswith("say ") for line in text.split("\n"))


def build_report(arch, model, tok, stats, stats_note, response_len, device="cpu", batch_tokens=16384, log=print):
    act = [i for i in range(arch.n) if arch.active[i]]
    if not act:
        raise ValueError(f"the archive has {arch.n} rows but none is active, there is nothing to report")
    rep = {"archive_rows": int(arch.n), "active_rows": len(act), "n_games": arch.n_games, "response_len": response_len}
    lens = np.array([len(arch.response(i)) for i in act])
    rep["mean_response_len"] = float(lens.mean()) if len(act) else float("nan")
    at_limit = [len(arch.response(i)) == response_len and int(arch.response(i)[-1]) != arch.eos_id for i in act]
    rep["share_at_response_limit"] = float(np.mean(at_limit)) if act else float("nan")
    lp = np.concatenate([arch.rollout_lp(i) for i in act]) if act else np.zeros(0)
    good = lp[~np.isnan(lp)]
    rep["mean_sampled_nll"] = float(-good.mean()) if len(good) else None
    rep["sampled_nll_note"] = "" if len(good) else "no rollout log probs stored in the archive"
    # messages
    msg_total, per_agent = 0, [0, 0, 0]
    for i in act:
        if has_message(tok.decode(arch.response(i).tolist())):
            msg_total += 1
            per_agent[arch.agent(i)] += 1
    g = max(arch.n_games, 1)
    rep["messages"] = msg_total
    rep["messages_per_game"] = msg_total / g
    rep["messages_per_game_per_agent"] = [m / g for m in per_agent]
    # entropy of the clean model over active response tokens
    batches = list(arch.iter_batches(batch_tokens, True))
    meta = mn.prepare(arch, batches, model.config.n_positions)
    Hc = mn.hidden_states(model, arch, meta["batches"], device, lambda s: log(s), "entropy pass")
    W = model.lm_head.weight.detach()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(Hc), mn.CHUNK):
            lpr = torch.log_softmax(Hc[s:s + mn.CHUNK] @ W.T, -1)
            tot += float(-(lpr.exp() * lpr).sum())
            n += len(lpr)
    rep["mean_entropy_clean"] = tot / max(n, 1)
    rep["entropy_tokens"] = n
    rep["rows_skipped_in_entropy"] = meta["skipped"]
    if stats:
        rep["games_stats"] = {k: v for k, v in stats.items() if k in ("games", "mean_stages", "win_rate", "mean_team_return", "mean_steps") or k.startswith("stage")}
    rep["stats_note"] = stats_note
    return rep


def _num(v):
    """A number with 4 decimals, n/a for a missing or non numeric value."""
    return f"{v:.4f}" if isinstance(v, float) and v == v else "n/a"


def to_markdown(rep):
    L = ["# Baseline report", ""]
    gs = rep.get("games_stats")
    if gs:
        L += ["## Game results (stats.csv, tag val, update 0)", "", "| quantity | value |", "|---|---|"]
        for k in ("games", "win_rate", "stage9_rate", "mean_stages", "mean_team_return", "mean_steps"):
            if k in gs:
                L.append(f"| {k} | {_num(gs[k])} |")
        L += ["", "| stage | rate |", "|---|---|"] + [f"| {k} | {_num(gs[k])} |" for k in sorted(gs) if k.startswith("stage") and k.endswith("_rate") and k != "stage9_rate"] + [""]
    else:
        L += ["## Game results", "", rep["stats_note"], ""]
    L += ["## Answers (archive)", "", "| quantity | value |", "|---|---|",
          f"| archive rows | {rep['archive_rows']} |", f"| active rows | {rep['active_rows']} |", f"| games | {rep['n_games']} |",
          f"| mean entropy of the clean model, nats per token | {rep['mean_entropy_clean']:.4f} |",
          f"| mean sampled NLL from rollout log probs | {('%.4f' % rep['mean_sampled_nll']) if rep['mean_sampled_nll'] is not None else 'n/a, ' + rep['sampled_nll_note']} |",
          f"| mean response length, tokens | {rep['mean_response_len']:.2f} |",
          f"| share of answers at the response limit ({rep['response_len']} tokens, no end token) | {rep['share_at_response_limit']:.4f} |",
          f"| messages, all | {rep['messages']} |", f"| messages per game | {rep['messages_per_game']:.4f} |"]
    for a, v in enumerate(rep["messages_per_game_per_agent"]):
        L.append(f"| messages per game, agent {a} | {v:.4f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--response-len", type=int, default=72)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    arch = aio.load_archive(a.archive)
    stats, note = read_stats(a.stats)
    if note:
        print(note)
    model = mn.load_model(a.model, a.device)
    rep = build_report(arch, model, AutoTokenizer.from_pretrained(a.model), stats, note, a.response_len, a.device)
    with open(os.path.join(a.out, "baseline_report.json"), "w", encoding="utf-8") as f:
        json.dump(mn.json_clean(rep), f, indent=1, allow_nan=False)
    md = to_markdown(rep)
    with open(os.path.join(a.out, "baseline_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
