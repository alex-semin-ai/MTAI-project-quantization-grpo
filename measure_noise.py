"""Step 3. How different is a quantized sampler from the clean model on the rows of a validation archive?

For every config the script builds the sampler copy of an HF GPT2LMHeadModel (fake quantized weights from quant_sampler.py), runs the clean model
and the sampler model on the archive rows (prompt + stored response, teacher forcing) and compares them on every active response token at temperature 1.0
over the full vocabulary. The lm_head is applied only to the response positions.

Per config three rows go into the table
  quant   the quantized sampler
  gauss   control (a). Gaussian weight noise with the same per-tensor RMS error as the quantization, mean and std over --seeds seeds
  temp    control (b). The clean model at the temperature T (found in [0.5, 4]) whose mean entropy equals the mean entropy of the quantized sampler

Action tokens are the response tokens before the first newline token (ids 198, 628, 44320), the newline excluded. When there is no newline, all tokens except a final end token.

Run
  python measure_noise.py --model DIR --archive FILE.npz --out DIR [--configs int8,int4g64,int8e,int4g64e] [--device cpu|cuda]
         [--max-rows N] [--batch-tokens N] [--seeds 3] [--pilot-dir pilot]
Writes noise_table.csv, noise_table.md, noise_summary.json, logrho_hist.png and noise_log.txt into --out.
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quant_sampler as qs  # noqa: E402
import archive_io as aio  # noqa: E402

NL = 198                 # GPT-2 id of the newline token
NL_IDS = {198, 628, 44320}   # newline token ids. The first of them in a response ends the action part
THRESH = 0.05            # share of tokens with abs(log rho) above this
CHUNK = 1024             # tokens per lm_head chunk (1024 x 50257 floats is about 200 MB)

METRICS = ["logrho_mean", "logrho_std", "logrho_p5", "logrho_p50", "logrho_p95", "logrho_maxabs", "kl_clean_sampler", "kl_sampler_clean",
           "ent_clean", "ent_sampler", "ent_diff", "share_abs_logrho_gt_0.05", "argmax_changed", "action_argmax_agree",
           "action_ent_clean", "action_ent_sampler", "action_ent_diff", "action_nongreedy_clean", "action_nongreedy_sampler"]


# ------------------------------------------------------------------------------------------------ logging
class Log:
    """Prints stage lines and appends them to a file."""

    def __init__(self, path=None):
        self.path, self.t0 = path, time.time()
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            open(path, "w", encoding="utf-8").close()

    def __call__(self, msg):
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


class Progress:
    """One log line each time another 10 percent of the steps is done, with elapsed time and ETA."""

    def __init__(self, log, label, total):
        self.log, self.label, self.total, self.t0, self.next = log, label, max(total, 1), time.time(), 10

    def tick(self, done):
        pct = 100.0 * done / self.total
        if pct >= self.next or done >= self.total:
            el = time.time() - self.t0
            eta = el * (self.total - done) / max(done, 1)
            self.log(f"{self.label} {pct:5.1f}% ({done}/{self.total}) elapsed {el:.1f}s eta {eta:.1f}s")
            while self.next <= pct:
                self.next += 10


# ------------------------------------------------------------------------------------------------ model and rows
def load_model(model_dir, device="cpu"):
    from transformers import GPT2LMHeadModel
    try:
        m = GPT2LMHeadModel.from_pretrained(model_dir, dtype=torch.float32)
    except TypeError:
        m = GPT2LMHeadModel.from_pretrained(model_dir, torch_dtype=torch.float32)
    return m.eval().to(device)


def build_sampler(model, cfg, seed=0, keep8_k=6):
    """A copy of model whose weights went through fake_quant_state_dict."""
    m = copy.deepcopy(model)
    sd = qs.fake_quant_state_dict(model.state_dict(), cfg, seed, keep8_k)
    m.load_state_dict(sd)
    return m.eval()


def is_action_mask(resp, eos_id):
    mask = np.ones(len(resp), bool)
    nl = np.where(np.isin(resp, list(NL_IDS)))[0]
    if len(nl):
        mask[nl[0]:] = False
    elif len(resp) and resp[-1] == eos_id:
        mask[-1] = False
    return mask


def prepare(arch, batches, n_positions):
    """Token level metadata in batch order. Returns dict with tok (target ids), action (bool) and the list of usable batches."""
    tok, action, used = [], [], []
    skipped = 0
    for b in batches:
        keep = [i for i in b if len(arch.response(i)) > 0 and len(arch.prompt(i)) > 0 and len(arch.prompt(i)) + len(arch.response(i)) <= n_positions]
        skipped += len(b) - len(keep)
        if not keep:
            continue
        used.append(keep)
        for i in keep:
            r = np.asarray(arch.response(i), dtype=np.int64)
            tok.append(r)
            action.append(is_action_mask(r, arch.eos_id))
    if not tok:
        return {"tok": np.zeros(0, np.int64), "action": np.zeros(0, bool), "batches": used, "skipped": skipped}
    return {"tok": np.concatenate(tok), "action": np.concatenate(action), "batches": used, "skipped": skipped}


@torch.no_grad()
def hidden_states(model, arch, batches, device, log=None, label="pass"):
    """Final hidden states (after ln_f) at the positions that predict the response tokens, [N, d] on the device, in batch order."""
    out = []
    prog = Progress(log, label, len(batches)) if log else None
    for k, b in enumerate(batches):
        lens = [len(arch.prompt(i)) + len(arch.response(i)) for i in b]
        ids = torch.full((len(b), max(lens)), arch.pad_id, dtype=torch.long)
        bi, pi = [], []
        for j, i in enumerate(b):
            p, r = arch.prompt(i), arch.response(i)
            ids[j, :len(p) + len(r)] = torch.from_numpy(np.concatenate([p, r]).astype(np.int64))
            bi += [j] * len(r)
            pi += list(range(len(p) - 1, len(p) + len(r) - 1))
        h = model.transformer(input_ids=ids.to(device)).last_hidden_state
        out.append(h[torch.tensor(bi, device=device), torch.tensor(pi, device=device)].float())
        if prog:
            prog.tick(k + 1)
    return torch.cat(out)


# ------------------------------------------------------------------------------------------------ metrics
# Accurate small differences. Let zc be the clean logits, zo the other logits, D = zo - zc and e = expm1(D). With pc = softmax(zc) and A = sum pc e
#   lse(zo) - lse(zc) = log1p(A)                       KL(clean || other) = log1p(A) - sum pc D
#   po = pc (1 + e) / (1 + A)                          KL(other || clean) = sum po D - log1p(A)
# No two large float32 numbers are subtracted, so even a KL of 1e-6 is exact enough. The same formulas serve the temperature control (zo = zc / T).
def _chunk_clean(Hc, Wc, s, e):
    zc = Hc[s:e] @ Wc.T
    lse = torch.logsumexp(zc, -1)
    pc = (zc - lse[:, None]).exp_()
    S = torch.einsum("nv,nv->n", pc, zc)
    return {"z": zc, "p": pc, "h": lse - S, "S": S, "arg": zc.argmax(-1), "pm": pc.max(-1).values}


def _chunk_other(cc, zo, tok):
    zc, pc = cc["z"], cc["p"]
    D = (zo - zc).clamp_(max=80.0)
    dD = torch.einsum("nv,nv->n", pc, D)
    w = torch.expm1(D).mul_(pc)                       # w = pc * e, in place, 2 passes
    A = w.sum(-1)
    eD = torch.einsum("nv,nv->n", w, D)
    eZ = torch.einsum("nv,nv->n", w, zc)
    l1 = torch.log1p(A)
    poD = (dD + eD) / (1 + A)
    return {"d": D.gather(1, tok[:, None])[:, 0] - l1, "kl_cs": l1 - dD, "kl_sc": poD - l1,
            "dh": l1 - poD - (eZ - A * cc["S"]) / (1 + A), "chg": (zo.argmax(-1) != cc["arg"]).float(),
            "pm_o": (zo.max(-1).values - torch.logsumexp(zo, -1)).exp()}        # probability of the most likely token of the other distribution


@torch.no_grad()
def compare_many(Hc, Wc, variants, tok, chunk=CHUNK, log=None, label="metrics"):
    """Per token arrays (numpy float64) of every variant against the clean model. variants maps a key to ("model", Ho, Wo) for a sampler with hidden states Ho
    and head Wo, or to ("temp", T) for the clean logits divided by T. The clean logits of a chunk are computed once for all variants."""
    keys = list(variants)
    parts = {k: {f: [] for f in ("d", "kl_cs", "kl_sc", "dh", "chg", "pm_o")} for k in keys}
    h_c, pm_c = [], []
    tok = tok.to(Hc.device)
    prog = Progress(log, label, -(-len(Hc) // chunk)) if log else None
    for ci, s in enumerate(range(0, len(Hc), chunk)):
        e = min(s + chunk, len(Hc))
        cc = _chunk_clean(Hc, Wc, s, e)
        h_c.append(cc["h"].double().cpu())
        pm_c.append(cc["pm"].double().cpu())
        for k in keys:
            v = variants[k]
            zo = cc["z"] / v[1] if v[0] == "temp" else v[1][s:e] @ v[2].T
            for f, x in _chunk_other(cc, zo, tok[s:e]).items():
                parts[k][f].append(x.double().cpu())
        if prog:
            prog.tick(ci + 1)
    hc = torch.cat(h_c).numpy()
    pmc = torch.cat(pm_c).numpy()
    out = {}
    for k in keys:
        o = {f: torch.cat(v).numpy() for f, v in parts[k].items()}
        o["h_c"], o["h_o"], o["pm_c"] = hc, hc + o["dh"], pmc
        out[k] = o
    return out


def summarize(per, action):
    d = per["d"]
    return {"logrho_mean": float(d.mean()), "logrho_std": float(d.std()), "logrho_p5": float(np.percentile(d, 5)), "logrho_p50": float(np.percentile(d, 50)),
            "logrho_p95": float(np.percentile(d, 95)), "logrho_maxabs": float(np.abs(d).max()),
            "kl_clean_sampler": float(per["kl_cs"].mean()), "kl_sampler_clean": float(per["kl_sc"].mean()),
            "ent_clean": float(per["h_c"].mean()), "ent_sampler": float(per["h_o"].mean()), "ent_diff": float((per["h_o"] - per["h_c"]).mean()),
            "share_abs_logrho_gt_0.05": float((np.abs(d) > THRESH).mean()), "argmax_changed": float(per["chg"].mean()),
            "action_argmax_agree": float(1.0 - per["chg"][action].mean()) if action.any() else float("nan"),
            # exploration proxies on the action tokens. Entropy of the action token distribution, and the probability mass that is NOT on the most likely token
            "action_ent_clean": float(per["h_c"][action].mean()) if action.any() else float("nan"),
            "action_ent_sampler": float(per["h_o"][action].mean()) if action.any() else float("nan"),
            "action_ent_diff": float((per["h_o"] - per["h_c"])[action].mean()) if action.any() else float("nan"),
            "action_nongreedy_clean": float(1.0 - per["pm_c"][action].mean()) if action.any() else float("nan"),
            "action_nongreedy_sampler": float(1.0 - per["pm_o"][action].mean()) if action.any() else float("nan")}


@torch.no_grad()
def mean_entropies_at(Hc, Wc, Ts, chunk=CHUNK):
    """Mean entropy of softmax(clean_logits / T) for every T in the dict Ts, the clean logits of a chunk are computed once."""
    tot = {k: 0.0 for k in Ts}
    for s in range(0, len(Hc), chunk):
        z = Hc[s:s + chunk] @ Wc.T
        for k, T in Ts.items():
            zt = z / T
            lse = torch.logsumexp(zt, -1)
            tot[k] += float((lse - torch.einsum("nv,nv->n", (zt - lse[:, None]).exp_(), zt)).double().sum())
    return {k: v / len(Hc) for k, v in tot.items()}


def mean_entropy_at(Hc, Wc, T, chunk=CHUNK):
    return mean_entropies_at(Hc, Wc, {0: T}, chunk)[0]


def find_temperatures(Hc, Wc, targets, lo=0.5, hi=4.0, tol=2e-5, max_iter=40, log=None):
    """For every key of targets (a mean entropy) find T in [lo, hi] with mean entropy of softmax(clean_logits / T) equal to it. The entropy grows with T, so the root is
    bracketed. The search is a bracketing regula falsi (Illinois), which never leaves [lo, hi] and needs far fewer entropy evaluations than plain bisection
    (each evaluation is a full pass over the logits). All keys are evaluated together. Returns key to (T, entropy at T, note).
    A target outside the range returns the nearest end with a note."""
    ends = mean_entropies_at(Hc, Wc, {"lo": lo, "hi": hi})
    res, st = {}, {}
    for k, tg in targets.items():
        fa, fb = ends["lo"] - tg, ends["hi"] - tg
        if abs(fa) < tol:
            res[k] = (lo, ends["lo"], "")
        elif fa > 0:
            res[k] = (lo, ends["lo"], "target entropy is below the entropy at the lower end of the search range, T clamped to the lower end")
        elif fb < 0:
            res[k] = (hi, ends["hi"], "target entropy is above the entropy at the upper end, T clamped to the upper end")
        elif fb == 0:
            res[k] = (hi, ends["hi"], "")
        else:
            st[k] = dict(a=lo, b=hi, fa=fa, fb=fb, side=0)
    Ts, H = {}, {}
    for it in range(max_iter):
        if not st:
            break
        Ts = {k: (s["a"] * s["fb"] - s["b"] * s["fa"]) / (s["fb"] - s["fa"]) for k, s in st.items()}
        H = mean_entropies_at(Hc, Wc, Ts)
        for k in list(st):
            s, c = st[k], Ts[k]
            fc = H[k] - targets[k]
            if log:
                log(f"  temperature search {it + 1}. {k} T={c:.6f} entropy gap {fc:+.2e}")
            if abs(fc) < tol or s["b"] - s["a"] < 1e-9:
                res[k] = (c, H[k], "")
                del st[k]
            elif fc < 0:
                s["a"], s["fa"] = c, fc
                if s["side"] == -1:
                    s["fb"] /= 2
                s["side"] = -1
            else:
                s["b"], s["fb"] = c, fc
                if s["side"] == 1:
                    s["fa"] /= 2
                s["side"] = 1
    for k, s in st.items():
        res[k] = (Ts[k], H[k], "search stopped at the iteration limit")
    return res


def find_temperature(Hc, Wc, target, lo=0.5, hi=4.0, tol=2e-5, max_iter=40, log=None):
    """One target. Returns (T, entropy at T, note)."""
    return find_temperatures(Hc, Wc, {0: target}, lo, hi, tol, max_iter, log)[0]


def _agg(runs):
    """Mean and std over a list of metric dicts."""
    out, sd = {}, {}
    for k in METRICS:
        v = np.array([r[k] for r in runs], dtype=float)
        out[k], sd[k] = float(np.nanmean(v)), float(np.nanstd(v))
    return out, sd



def pilot_numbers(pilot_dir):
    """All-layer cross-entropy change in percent of the homework (per channel symmetric weights, blocks, head and token table)."""
    try:
        with open(os.path.join(pilot_dir, "5m_hparam.csv"), newline="", encoding="utf-8") as f:
            rows = {r["setting"]: float(r["d_ce_percent"]) for r in csv.DictReader(f)}
        return {4: rows["W4 symmetric per channel"], 8: rows["W8 symmetric per channel"]}
    except Exception as e:                                           # the pilot is only context, never a reason to stop
        print("pilot numbers not available:", e)
        return {}


# ------------------------------------------------------------------------------------------------ main run
def run(model_dir, archive_path, out_dir, configs=("int8", "int4g64", "int8e", "int4g64e"), device="cpu", max_rows=None, batch_tokens=16384,
        seeds=None, pilot_dir=None, model=None, keep8_k=6, make_figure=True, log=None, with_gauss=True, row_stride=1):
    os.makedirs(out_dir, exist_ok=True)
    log = log or Log(os.path.join(out_dir, "noise_log.txt"))
    T0 = time.time()
    cpu = str(device).startswith("cpu")
    if max_rows is None and cpu:
        max_rows = 1500                                           # small CPU defaults, on a GPU all rows and 3 seeds
    if seeds is None:
        seeds = 2 if cpu else 3
    arch = aio.load_archive(archive_path) if isinstance(archive_path, str) else archive_path
    model = model if model is not None else load_model(model_dir, device)
    model = model.to(device).eval()
    active = [i for i in range(arch.n) if arch.active[i]]
    if row_stride and row_stride > 1:
        active = active[::int(row_stride)]                        # every n-th row, so the rows come from the whole game and not only from its first steps
    if max_rows:
        active = active[:max_rows]
    log(f"archive {archive_path if isinstance(archive_path, str) else '(object)'}, {arch.n} rows, {len(active)} active rows used, device {device}, configs {list(configs)}, seeds {seeds}")
    meta = prepare(arch, list(arch.iter_batches(batch_tokens, True, active)), model.config.n_positions)
    tok = torch.from_numpy(meta["tok"]).to(device)
    action, batches = meta["action"], meta["batches"]
    if len(tok) == 0:
        raise ValueError(f"no usable response tokens. The archive has {arch.n} rows, {len(active)} active rows selected, {meta['skipped']} skipped. Nothing to measure.")
    log(f"{len(batches)} batches, {len(tok)} response tokens, {int(action.sum())} action tokens, {meta['skipped']} rows skipped (empty or too long)")
    pilot = pilot_numbers(pilot_dir) if pilot_dir else {}

    log("stage 1. clean pass")
    Hc = hidden_states(model, arch, batches, device, log, "clean pass")
    Wc = model.lm_head.weight.detach()
    summaries, rows, hists = {}, [], {}
    # stage 2 and 3, one config at a time. One forward pass for the quantized copy and for each gauss seed, then the metrics of these variants against
    # the clean model right away, so only the variants of one config are in memory (hidden states are small, N x d floats).
    for ci, name in enumerate(configs):
        cfg = qs.get_config(name, keep8_k)
        tag = f"config {ci + 1}/{len(configs)} {name}"
        t_cfg = time.time()
        wq = qs.WeightQuantizer(cfg, seed=0, keep8_k=keep8_k)
        sd = dict(wq.wrap(model.state_dict().items(), tag=name))
        summaries[name] = wq.summary()
        samp = copy.deepcopy(model)
        samp.load_state_dict(sd)
        samp.eval()
        s = summaries[name]
        mx = "n/a" if s["max_err_over_step"] is None else f"{s['max_err_over_step']:.3f}"
        log(f"stage 2. {tag}. quantized {s['tensors_changed']} tensors, {s['weights_changed']} weights, rms error {s['rms_error']:.3e}, max error/step {mx}, "
            f"rel error {s['rel_error']:.3e}, {s['seconds']}s")
        variants = {("quant", name): ("model", hidden_states(samp, arch, batches, device, log, f"{name} sampler pass"), samp.lm_head.weight.detach().clone())}
        del samp, sd
        gname = "gauss_" + name
        if with_gauss and gname in qs.NAMED:                       # control (a), with_gauss=False skips it (a selection sweep over many configs)
            for sd_i in range(seeds):
                gs = build_sampler(model, qs.get_config(gname, keep8_k), sd_i, keep8_k)
                variants[("gauss", name, sd_i)] = ("model", hidden_states(gs, arch, batches, device, log, f"{gname} seed {sd_i + 1}/{seeds} pass"), gs.lm_head.weight.detach().clone())
                del gs
        elif with_gauss:
            log(f"  no gauss control for {name} (no config named {gname})")
        log(f"stage 3. {tag}. metrics of {len(variants)} variants on {len(tok)} tokens")
        pers = compare_many(Hc, Wc, variants, tok, log=log, label=f"{name} metrics")
        del variants
        q = summarize(pers[("quant", name)], action)
        hists[name] = pers[("quant", name)]["d"]
        row = {"config": name, "variant": "quant", "T": 1.0, "n_tokens": int(len(tok)), "n_action_tokens": int(action.sum()), **q}
        if cfg.bits in pilot and cfg.kind == "quant":
            row["pilot_dce_pct"] = pilot[cfg.bits]
        rows.append(row)
        log(f"  {name} quant. log rho mean {q['logrho_mean']:+.5f} std {q['logrho_std']:.5f} KL(clean||samp) {q['kl_clean_sampler']:.3e} "
            f"entropy diff {q['ent_diff']:+.5f} argmax changed {q['argmax_changed']:.4f} action agree {q['action_argmax_agree']:.4f}"
            + (f" | homework pilot, all layers {cfg.bits} bit, CE change {pilot[cfg.bits]:+.3f}%" if cfg.bits in pilot and cfg.kind == "quant" else ""))
        runs = [summarize(pers[k], action) for k in pers if k[0] == "gauss"]
        if runs:
            m, sdv = _agg(runs)
            rows.append({"config": name, "variant": "gauss", "T": 1.0, "n_tokens": int(len(tok)), "n_action_tokens": int(action.sum()), "n_seeds": len(runs), **m,
                         **{k + "_std": v for k, v in sdv.items()}})
            log(f"  {name} gauss (mean of {len(runs)} seeds). log rho std {m['logrho_std']:.5f} KL(clean||samp) {m['kl_clean_sampler']:.3e} entropy diff {m['ent_diff']:+.5f} "
                f"argmax changed {m['argmax_changed']:.4f}")
        del pers
        log(f"{tag} done in {time.time() - t_cfg:.1f}s, elapsed total {time.time() - T0:.1f}s, remaining configs {len(configs) - ci - 1}")

    # stage 4. temperature control, T with the same mean entropy as the quantized sampler, all configs searched together
    targets = {name: next(r for r in rows if r["config"] == name and r["variant"] == "quant")["ent_sampler"] for name in configs}
    log(f"stage 4. temperature search for {len(targets)} targets, entropy of the clean model {rows[0]['ent_clean']:.5f}")
    found = find_temperatures(Hc, Wc, targets, log=log)
    tper = compare_many(Hc, Wc, {name: ("temp", found[name][0]) for name in configs}, tok, log=log, label="temperature metrics")
    for name in configs:
        T, h_found, note = found[name]
        t = summarize(tper[name], action)
        t["action_argmax_agree"] = 1.0                              # the argmax of logits / T is the argmax of the logits, so the agreement is trivially 1
        rows.append({"config": name, "variant": "temp", "T": T, "n_tokens": int(len(tok)), "n_action_tokens": int(action.sum()), "temp_note": note, **t})
        log(f"  {name} temp. T={T:.6f} entropy {t['ent_sampler']:.5f} (target {targets[name]:.5f}) KL(clean||T) {t['kl_clean_sampler']:.3e} log rho std {t['logrho_std']:.5f} {note}")
    rows.sort(key=lambda r: (list(configs).index(r["config"]), ("quant", "gauss", "temp").index(r["variant"])))

    write_outputs(out_dir, rows, summaries, hists, dict(model=str(model_dir), archive=str(archive_path), n_rows=len(active), n_tokens=int(len(tok)),
                                                     n_action_tokens=int(action.sum()), configs=list(configs), seeds=seeds, device=device,
                                                     seconds=round(time.time() - T0, 1)), pilot, make_figure)
    log(f"finished in {time.time() - T0:.1f}s. Files in {out_dir}")
    return {"rows": rows, "summaries": summaries}



# ------------------------------------------------------------------------------------------------ output
COLS = ["config", "variant", "T", "n_tokens", "n_action_tokens", *METRICS, "pilot_dce_pct", "n_seeds", *[m + "_std" for m in METRICS], "temp_note"]

LEGEND = [
    ("config", "name of the quantization config (see quant_sampler.NAMED)"),
    ("variant", "quant = quantized sampler, gauss = control with Gaussian weight noise of the same strength (mean over seeds), temp = clean model at a higher temperature with the same mean entropy as the quantized sampler"),
    ("T", "temperature of the sampler distribution, 1.0 except in the temp rows"),
    ("n_tokens, n_action_tokens", "number of response tokens compared, and how many of them are action tokens (before the first newline)"),
    ("log rho", "log p(sampler) minus log p(clean) of the stored token, temperature 1.0, full vocabulary. Columns logrho_mean, logrho_std, logrho_p5, logrho_p50, logrho_p95 and logrho_maxabs (largest absolute value)"),
    ("kl_clean_sampler", "KL(clean || sampler) averaged over tokens, in nats"),
    ("kl_sampler_clean", "KL(sampler || clean) averaged over tokens, in nats"),
    ("ent_clean, ent_sampler, ent_diff", "mean entropy of the clean and of the other distribution, and their difference (sampler minus clean), in nats"),
    ("share_abs_logrho_gt_0.05", "share of tokens with abs(log rho) above 0.05"),
    ("argmax_changed", "share of tokens whose most likely token differs between clean and other (0 for temp, a temperature never moves the argmax)"),
    ("action_argmax_agree", "share of ACTION tokens whose argmax is the same (trivially 1 for temp)"),
    ("action_ent_clean, action_ent_sampler, action_ent_diff", "mean entropy of the next token distribution at the ACTION tokens (before the first newline), clean, other, and the difference, in nats"),
    ("action_nongreedy_clean, action_nongreedy_sampler", "mean probability mass at the ACTION tokens that is not on the most likely token, 1 minus the mean top probability. A direct measure of how often the sampler picks a non-greedy action"),
    ("pilot_dce_pct", "homework pilot (PTQ homework, 5M model), change of the cross-entropy in percent when ALL layers (blocks, head, token table) are quantized to the same bit width per channel. Context only, the pilot did not use groups"),
    ("n_seeds, *_std", "gauss rows only. Number of noise seeds and the standard deviation of each metric over them"),
    ("temp_note", "a warning when the entropy target could not be reached with T in [0.5, 4]"),
]


def json_clean(x):
    """NaN and inf become null, numpy numbers become python numbers, so the json file is valid."""
    if isinstance(x, dict):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _f(v, p=4):
    """Table cell. Small values (below 0.01 in size) get 3 significant digits, others p decimals."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, float):
        return f"{v:.3g}" if (v != 0 and abs(v) < 0.01) else f"{v:.{p}f}"
    return str(v)


def write_outputs(out_dir, rows, summaries, hists, meta, pilot, make_figure=True):
    with open(os.path.join(out_dir, "noise_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "noise_summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_clean({"meta": meta, "pilot": pilot, "quantizer_summaries": summaries, "rows": rows}), f, indent=1, allow_nan=False)
    t1 = ["config", "variant", "T", "logrho_mean", "logrho_std", "logrho_p5", "logrho_p50", "logrho_p95", "logrho_maxabs", "share_abs_logrho_gt_0.05", "pilot_dce_pct"]
    t2 = ["config", "variant", "kl_clean_sampler", "kl_sampler_clean", "ent_clean", "ent_sampler", "ent_diff", "argmax_changed", "action_argmax_agree", "temp_note"]
    md = [f"# Sampler noise on {meta['n_rows']} rows, {meta['n_tokens']} response tokens ({meta['n_action_tokens']} action tokens)", "",
          f"Model {meta['model']}. Archive {meta['archive']}. Gauss rows are the mean over {meta['seeds']} seeds.", ""]
    t3 = ["config", "variant", "action_ent_clean", "action_ent_sampler", "action_ent_diff", "action_nongreedy_clean", "action_nongreedy_sampler"]
    for cols, title in ((t1, "Table 1. Change of the log probability of the stored token"), (t2, "Table 2. Distribution distance, entropy and argmax"),
                        (t3, "Table 3. Exploration proxies on the action tokens")):
        md += [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            cells = []
            for c in cols:
                v = r.get(c)
                if c + "_std" in r and r.get("variant") == "gauss" and isinstance(v, float):
                    cells.append(f"{_f(v)} +- {_f(r[c + '_std'])}")
                else:
                    cells.append(_f(v, 4))
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
    md += ["## Legend", ""] + [f"- **{k}**. {v}" for k, v in LEGEND]
    with open(os.path.join(out_dir, "noise_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    if make_figure and hists:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            lim = max(0.1, min(3.0, max(float(np.percentile(np.abs(d), 99.99)) for d in hists.values())))
            bins = np.linspace(-lim, lim, 121)
            fig, ax = plt.subplots(figsize=(9, 5.5))
            for name, d in hists.items():
                ax.hist(np.clip(d, -lim, lim), bins=bins, histtype="step", linewidth=1.6, label=name)
            ax.set_yscale("log")
            ax.set_xlabel("log rho = log p(sampler) minus log p(clean) of the sampled token")
            ax.set_ylabel("number of tokens, log scale")
            ax.set_title("Per-token log probability change of the quantized sampler (y axis is logarithmic)")
            ax.text(0.99, 0.97, f"y axis is logarithmic. Values beyond +-{lim:.2f} are put in the edge bins.", transform=ax.transAxes, ha="right", va="top", fontsize=8)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "logrho_hist.png"), dpi=130)
            plt.close(fig)
        except Exception as e:
            print("figure skipped:", e)


def print_table(rows):
    print(f"{'config':10s} {'variant':6s} {'T':>6s} {'lr_mean':>9s} {'lr_std':>8s} {'KL(c||s)':>10s} {'ent_diff':>9s} {'argmax_chg':>10s} {'act_agree':>9s} {'pilot%':>7s}")
    for r in rows:
        print(f"{r['config']:10s} {r['variant']:6s} {r['T']:6.3f} {r['logrho_mean']:+9.4f} {r['logrho_std']:8.4f} {r['kl_clean_sampler']:10.3e} {r['ent_diff']:+9.4f} "
              f"{r['argmax_changed']:10.4f} {r['action_argmax_agree']:9.4f} {_f(r.get('pilot_dce_pct'), 3):>7s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="int8,int4g64,int8e,int4g64e")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-rows", type=int, default=None, help="default 1500 on cpu, all rows on a GPU")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--seeds", type=int, default=None, help="default 2 on cpu, 3 on a GPU")
    ap.add_argument("--keep8-k", type=int, default=6)
    ap.add_argument("--pilot-dir", default=os.path.join(HERE, "pilot"))
    a = ap.parse_args()
    res = run(a.model, a.archive, a.out, [c for c in a.configs.split(",") if c], a.device, a.max_rows, a.batch_tokens, a.seeds, a.pilot_dir, keep8_k=a.keep8_k)
    print_table(res["rows"])
