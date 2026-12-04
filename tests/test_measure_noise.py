"""Tests of measure_noise.py on a small random-weight GPT-2 and a tiny synthetic archive.   python tests/test_measure_noise.py"""
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import archive_io as aio  # noqa: E402
import measure_noise as mn  # noqa: E402

FAILED = []
COUNT = [0]


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        FAILED.append(name)


def main():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    V = 400
    model = GPT2LMHeadModel(GPT2Config(vocab_size=V, n_embd=96, n_head=3, n_layer=2, n_positions=128, n_ctx=128, bos_token_id=0, eos_token_id=0)).eval()
    rng = np.random.RandomState(1)
    prompts, resps = [], []
    for _ in range(30):
        prompts.append(rng.randint(1, V, rng.randint(5, 30)).tolist())
        r = rng.randint(1, V, rng.randint(2, 8)).tolist()
        if rng.rand() < 0.7:
            r[rng.randint(0, len(r))] = mn.NL                      # a newline inside the response
        resps.append(r)
    act = [True] * 30
    act[4] = False
    arch = aio.from_rows(prompts, resps, active=act, pad_id=0, eos_id=0)
    out = tempfile.mkdtemp()
    res = mn.run("(tiny)", arch, out, ["off", "int4g64"], device="cpu", seeds=2, model=model, batch_tokens=400, pilot_dir=os.path.join(ROOT, "pilot"),
                 make_figure=True, log=lambda s: None)
    rows = {(r["config"], r["variant"]): r for r in res["rows"]}
    off = rows[("off", "quant")]
    check("mode off gives zero KL and zero log rho", off["kl_clean_sampler"] == 0 and off["kl_sampler_clean"] == 0 and off["logrho_maxabs"] == 0 and off["argmax_changed"] == 0,
          (off["kl_clean_sampler"], off["logrho_maxabs"]))
    q = rows[("int4g64", "quant")]
    check("int4 gives positive KL and log rho spread", q["kl_clean_sampler"] > 0 and q["kl_sampler_clean"] > 0 and q["logrho_std"] > 0, (q["kl_clean_sampler"], q["logrho_std"]))
    g = rows[("int4g64", "gauss")]
    check("gauss control present with std over seeds", g["n_seeds"] == 2 and "kl_clean_sampler_std" in g and g["kl_clean_sampler"] > 0)
    t = rows[("int4g64", "temp")]
    check("temperature control matches the sampler entropy within 1e-3", abs(t["ent_sampler"] - q["ent_sampler"]) < 1e-3 or t["temp_note"], (t["ent_sampler"], q["ent_sampler"], t["T"], t["temp_note"]))
    check("temperature argmax agreement is trivially 1", t["action_argmax_agree"] == 1.0 and t["argmax_changed"] == 0)
    check("off temp row has T = 1 and zero KL", abs(rows[("off", "temp")]["T"] - 1.0) < 1e-3 and rows[("off", "temp")]["kl_clean_sampler"] < 1e-6)
    # independent recomputation of the token count and log rho for int4
    active = [i for i in range(30) if act[i]]
    n_tok = sum(len(resps[i]) for i in active)
    check("only active rows are used", q["n_tokens"] == n_tok, (q["n_tokens"], n_tok))
    n_action = 0
    for i in active:
        r = np.asarray(resps[i])
        nl = np.where(r == mn.NL)[0]
        n_action += int(nl[0]) if len(nl) else len(r)
    check("action tokens stop before the first newline", q["n_action_tokens"] == n_action, (q["n_action_tokens"], n_action))
    # direct check of log rho against a full forward pass of both models
    cfg = mn.qs.get_config("int4g64")
    samp = mn.build_sampler(model, cfg)
    ds = []
    with torch.no_grad():
        for i in active:
            ids = torch.tensor([prompts[i] + resps[i]])
            lc = torch.log_softmax(model(ids).logits[0], -1)
            ls = torch.log_softmax(samp(ids).logits[0], -1)
            p = len(prompts[i])
            for j, tk in enumerate(resps[i]):
                ds.append(float(ls[p - 1 + j, tk] - lc[p - 1 + j, tk]))
    check("log rho mean and std agree with a plain forward pass", abs(np.mean(ds) - q["logrho_mean"]) < 1e-5 and abs(np.std(ds) - q["logrho_std"]) < 1e-5,
          (np.mean(ds), q["logrho_mean"]))
    for f in ("noise_table.csv", "noise_table.md", "noise_summary.json", "logrho_hist.png"):
        check(f"output file {f}", os.path.exists(os.path.join(out, f)))
    md = open(os.path.join(out, "noise_table.md"), encoding="utf-8").read()
    check("markdown has a legend", "## Legend" in md and "log rho" in md)
    # accuracy of the stable KL and entropy formulas against a plain float64 computation, small and large differences, and the temperature variant
    Hc_, Wc_ = torch.randn(40, 96), torch.randn(V, 96) * 0.4
    tk = torch.randint(0, V, (40,))
    for eps in (1e-3, 0.1):
        Ho_, Wo_ = Hc_ + eps * torch.randn(40, 96), Wc_ + eps * 0.1 * torch.randn(V, 96)
        got = mn.compare_many(Hc_, Wc_, {"a": ("model", Ho_, Wo_), "b": ("temp", 1.3)}, tk, chunk=16)
        for key, zo in (("a", Ho_.double() @ Wo_.double().T), ("b", (Hc_.double() @ Wc_.double().T) / 1.3)):
            zc = Hc_.double() @ Wc_.double().T
            lc, lo = torch.log_softmax(zc, -1), torch.log_softmax(zo, -1)
            kl_cs = (lc.exp() * (lc - lo)).sum(-1).numpy()
            kl_sc = (lo.exp() * (lo - lc)).sum(-1).numpy()
            dh = (-(lo.exp() * lo).sum(-1) + (lc.exp() * lc).sum(-1)).numpy()
            d = (lo.gather(1, tk[:, None])[:, 0] - lc.gather(1, tk[:, None])[:, 0]).numpy()
            g = got[key]
            tol = lambda ref: 2e-3 * np.abs(ref).max() + 1e-8          # noqa: E731
            check(f"stable formulas match float64, variant {key}, eps {eps}", np.abs(g["kl_cs"] - kl_cs).max() < tol(kl_cs) and np.abs(g["kl_sc"] - kl_sc).max() < tol(kl_sc)
                  and np.abs(g["dh"] - dh).max() < tol(dh) and np.abs(g["d"] - d).max() < tol(d), (float(np.abs(g["kl_cs"] - kl_cs).max()), float(kl_cs.max())))
    # temperature search on its own
    H = torch.randn(50, 96)
    W = torch.randn(V, 96) * 0.3
    target = mn.mean_entropy_at(H, W, 1.7)
    T, h, note = mn.find_temperature(H, W, target)
    check("find_temperature recovers a known T", abs(T - 1.7) < 5e-3 and abs(h - target) < 1e-3 and note == "", (T, h, target))
    T2, _, note2 = mn.find_temperature(H, W, target=0.0)
    check("unreachable target is clamped with a note", T2 == 0.5 and note2 != "")
    Tl, hl, notel = mn.find_temperature(H, W, mn.mean_entropy_at(H, W, 0.8))
    check("a lower entropy target gets T below 1", abs(Tl - 0.8) < 5e-3 and notel == "", Tl)
    import json
    js = open(os.path.join(out, "noise_summary.json"), encoding="utf-8").read()
    check("json has no NaN", "NaN" not in js and json.loads(js) is not None)
    check("temp_note is in the markdown table", "temp_note" in md)

    # the exploration proxies on the action tokens, against a plain float64 computation
    g = torch.Generator().manual_seed(5)
    Hc = torch.randn(60, 16, generator=g)
    Wc = torch.randn(40, 16, generator=g)
    Wo = Wc + 0.3 * torch.randn(40, 16, generator=g)
    tok = torch.randint(0, 40, (60,), generator=g)
    act = np.zeros(60, bool)
    act[::3] = True
    per = mn.compare_many(Hc, Wc, {"k": ("model", Hc, Wo)}, tok)["k"]
    s = mn.summarize(per, act)
    zc, zo = (Hc.double() @ Wc.double().T), (Hc.double() @ Wo.double().T)
    pc, po = torch.softmax(zc, -1), torch.softmax(zo, -1)
    hc, ho = -(pc * pc.log()).sum(-1), -(po * po.log()).sum(-1)
    a = torch.from_numpy(act)
    check("action entropy of the clean and the other distribution match a float64 computation", abs(s["action_ent_clean"] - float(hc[a].mean())) < 1e-4 and abs(s["action_ent_sampler"] - float(ho[a].mean())) < 1e-4,
          (s["action_ent_clean"], float(hc[a].mean()), s["action_ent_sampler"], float(ho[a].mean())))
    check("action entropy difference is sampler minus clean", abs(s["action_ent_diff"] - (s["action_ent_sampler"] - s["action_ent_clean"])) < 1e-6)
    check("non-greedy mass is 1 minus the top probability at the action tokens", abs(s["action_nongreedy_clean"] - float(1 - pc.max(-1).values[a].mean())) < 1e-4
          and abs(s["action_nongreedy_sampler"] - float(1 - po.max(-1).values[a].mean())) < 1e-4, (s["action_nongreedy_clean"], float(1 - pc.max(-1).values[a].mean())))
    s0 = mn.summarize(mn.compare_many(Hc, Wc, {"k": ("model", Hc, Wc)}, tok)["k"], act)
    check("a copy of the clean model has zero action entropy change and equal non-greedy mass", abs(s0["action_ent_diff"]) < 1e-6 and abs(s0["action_nongreedy_sampler"] - s0["action_nongreedy_clean"]) < 1e-6)
    sT = mn.summarize(mn.compare_many(Hc, Wc, {"k": ("temp", 2.0)}, tok)["k"], act)
    check("a higher temperature raises the action entropy and the non-greedy mass", sT["action_ent_diff"] > 0 and sT["action_nongreedy_sampler"] > sT["action_nongreedy_clean"])
    print(f"\n{COUNT[0] - len(FAILED)} passed, {len(FAILED)} failed of {COUNT[0]}")
    if FAILED:
        print("FAILED:", FAILED)
        sys.exit(1)


if __name__ == "__main__":
    main()
