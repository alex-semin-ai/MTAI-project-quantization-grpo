"""Tests of the exploration metrics of qsampler_hook.py (action_say_masks, explore_token_metrics and their call in after_old_log_prob). No verl-agent, no GPU.
Usage  python tests/test_explore_hook.py"""
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qsampler_hook as qh  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


NL, EOS = 198, 50256
# rows. 0 action, newline, say, eos | 1 action only then eos | 2 action fills the row, no eos | 3 empty after padding
resp = torch.tensor([[5, 6, NL, 7, 8, EOS, EOS, EOS],
                     [5, 6, 9, EOS, EOS, EOS, EOS, EOS],
                     [5, 6, 9, 4, 3, 2, 1, 8],
                     [EOS, EOS, EOS, EOS, EOS, EOS, EOS, EOS]])
valid = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0],
                      [1, 1, 1, 1, 0, 0, 0, 0],
                      [1, 1, 1, 1, 1, 1, 1, 1],
                      [1, 0, 0, 0, 0, 0, 0, 0]]).bool()
a, s = qh.action_say_masks(resp, valid)
check("row 0, the action part is the tokens before the first newline", a[0].tolist() == [True, True, False, False, False, False, False, False], a[0].tolist())
check("row 0, the say part is the newline and the text after it, without end-of-text", s[0].tolist() == [False, False, True, True, True, False, False, False], s[0].tolist())
check("row 1, the end-of-text after the action is not an action token", a[1].tolist() == [True, True, True, False, False, False, False, False] and not bool(s[1].any()), a[1].tolist())
check("row 2, a row full of action tokens", bool(a[2].all()) and not bool(s[2].any()))
check("row 3, only an end-of-text token gives no action and no say tokens", not bool(a[3].any()) and not bool(s[3].any()))
check("the two parts never overlap and stay inside the valid tokens", not bool((a & s).any()) and bool(((a | s) & ~valid).sum() == 0))

torch.manual_seed(0)
B, L = resp.shape
rollout_lp = -torch.rand(B, L) - 0.1
old_lp = rollout_lp + 0.2 * torch.randn(B, L)


class FB:
    def __init__(self, d):
        self.batch = d


fb = FB({"responses": resp, "rollout_log_probs": rollout_lp, "old_log_probs": old_lp})
m = {}
qh.explore_token_metrics(fb, valid, m)
act = a & valid
check("action surprisal of the sampler is the mean of -log p over the action tokens", abs(m["explore/action_surprisal_sampler"] - float((-rollout_lp)[act].mean())) < 1e-6)
check("action surprisal of the learner uses the learner log-probabilities", abs(m["explore/action_surprisal_learner"] - float((-old_lp)[act].mean())) < 1e-6)
check("say surprisal is computed on the say tokens only", abs(m["explore/say_surprisal_sampler"] - float((-rollout_lp)[s].mean())) < 1e-6)
check("without the tensor entropys no exact entropy is reported", "explore/action_entropy_learner" not in m)
fb2 = FB({**fb.batch, "entropys": torch.rand(B, L)})
m2 = {}
qh.explore_token_metrics(fb2, valid, m2)
check("with the tensor entropys the exact mean entropy at the action tokens is reported", abs(m2["explore/action_entropy_learner"] - float(fb2.batch["entropys"][act].mean())) < 1e-6)
# sequence entropy. rows 0,1,2 have the actions (5,6), (5,6,9), (5,6,9,4,3,2,1,8), all different, row 3 has none
check("the whole action strings are all different, entropy is log of the number of rows", abs(m["explore/action_seq_entropy"] - math.log(3)) < 1e-9 and abs(m["explore/action_seq_distinct"] - 1.0) < 1e-9, m)
same = torch.tensor([[5, 6, NL, 1], [5, 6, NL, 2], [5, 6, NL, 3], [7, 6, NL, 3]])
v2 = torch.ones(4, 4, dtype=torch.bool)
fb3 = FB({"responses": same, "rollout_log_probs": -torch.ones(4, 4), "old_log_probs": -torch.ones(4, 4)})
m3 = {}
qh.explore_token_metrics(fb3, v2, m3)
p = [0.75, 0.25]
check("three equal action strings and one different one give the entropy of (3/4, 1/4)", abs(m3["explore/action_seq_entropy"] - (-sum(x * math.log(x) for x in p))) < 1e-9 and abs(m3["explore/action_seq_distinct"] - 0.5) < 1e-9, m3)

# the call inside after_old_log_prob, on and off
am = torch.cat([torch.ones(B, 4, dtype=torch.long), valid.long()], 1)
batch = FB({"responses": resp, "rollout_log_probs": rollout_lp, "old_log_probs": old_lp, "attention_mask": am})
qh.reload_settings({"EXPLORE_LOG": "1", "FASTRL": "1"})
mm = {}
qh.after_old_log_prob(batch, mm, 1, None)
check("after_old_log_prob adds the explore metrics when EXPLORE_LOG is on", "explore/action_surprisal_sampler" in mm and "qsampler/logrho_mean" in mm)
qh.reload_settings({"FASTRL": "1", "EXPLORE_LOG": "0"})
mm2 = {}
qh.after_old_log_prob(FB({"responses": resp, "rollout_log_probs": rollout_lp, "old_log_probs": old_lp, "attention_mask": am}), mm2, 1, None)
check("EXPLORE_LOG=0 switches them off and keeps the old metrics", not any(k.startswith("explore/") for k in mm2) and "qsampler/logrho_mean" in mm2)
qh.reload_settings({})
mm3 = {}
qh.after_old_log_prob(FB({"responses": resp, "rollout_log_probs": rollout_lp, "old_log_probs": old_lp, "attention_mask": am}), mm3, 1, None)
check("with every switch off nothing is added (classic behavior)", mm3 == {})
before = {k: v.clone() for k, v in batch.batch.items()}
check("the batch tensors are not changed by the metrics", all(torch.equal(before[k], batch.batch[k]) for k in before))

print("\n" + ("ALL PASSED" if not FAILED else "FAILED " + str(FAILED)))
sys.exit(1 if FAILED else 0)
