# GRPO fast runner with a quantized sampler

This folder is a second version of the GRPO runner of the 5M model. The classic runner in `experiment_results/grpo` is unchanged (a test compares its files with a manifest). Use the classic one whenever you want the old behavior.

The folder has two jobs.

1. It prepares the experiment "quantization of the sampler as noise for exploration". Steps 1 to 4 of the plan are done here, the GRPO runs (step 5) and the analysis (step 6) are the next stage.
2. It makes verl-agent faster. Your supervisor allowed changes to verl-agent, and the changes live in this folder as exact-text patches. The classic patches are applied first and are not touched.

## What is in it

| File | Step | What it does |
|---|---|---|
| `ptq_lib.py` | 2 | An unmodified copy of the library of your PTQ homework (sha256 `b20b4e9a...`). Its `qrange`, `calc_qparams`, `fake_quant` and `quant_weight` do the quantization math. |
| `quant_sampler.py` | 2 | INT8 per channel, INT4 in groups of 64, the variant with the token table, Gaussian noise of the same strength, a mixed INT4 variant that uses the sensitivity ranking of your homework (`pilot/5m_sensitivity_W4.csv`). A stream wrapper applies it to the weights while they go into vLLM. |
| `archive_io.py` | 1, 3 | The archive of validation rows (prompt tokens, answer tokens, log-probabilities of the sampler). |
| `baseline_report.py` | 1 | Baseline numbers from the archive. success rate, stages, entropy, the share of answers at the 72-token limit, messages per game. |
| `measure_noise.py` | 3 | Noise of each sampler without training. Change of the log-probability, KL both ways, entropy change, share of changed top choices, agreement on the action tokens, two controls (Gaussian weight noise of the same strength, a temperature with the same entropy). |
| `qsampler_hook.py` | 4 | The functions that the patched verl-agent calls. Everything is off without environment variables. |
| `patch_verl_agent_fast.py` | 4 | 29 exact-text patches for verl-agent. It applies the 20 classic patches first. |
| `cell_progress.py` | 1, 3, final | A progress bar with stages and a log of CPU, RAM and GPU use (resources.log, resources.csv, stages.log) for the three long cells. |
| `make_fast_notebook.py` | all | Builds `kaggle_grpo_fast_quant.ipynb` from your classic notebook. |
| `kaggle_grpo_fast_quant.ipynb` | all | The notebook for Kaggle. |
| `cells/` | 1, 3, final | The source of the new notebook cells. |
| `tests/` | all | Tests that run on a CPU, see below. |
| `pilot/` | 2 | The tables of your PTQ homework for the 5M model, used by the quantizer and printed next to the new numbers. |

## What was reused from your PTQ homework

- The quantization math of `ptq_lib.py`, as the file itself. INT8 per channel gives exactly the numbers of `ptq_lib.quant_weight` (a test checks it).
- The sensitivity ranking of the 5M model, for the mixed variant `q4m` (the 6 most sensitive tensors stay at 8 bits).
- The pilot numbers (all layers at 4 bits changed the cross-entropy by +2.0 percent) are printed in the noise table next to the new measurements.
- The data rows and the tokenization of the homework build a stand-in archive (teacher answers instead of sampler answers), so step 3 could run on real data before the first validation archive exists.

## Run order on Kaggle

The notebook explains the same in its first cell.

1. Cells 1 to 7 as in the classic notebook. Run smoke, then stress (`MODE`), as before. If vLLM fails with a CUDA graph error, set `CUDA_GRAPHS = False` in the settings cell.
2. `MODE = "real"`, run the settings cell, run **Prepare the command**.
3. **Step 1** baseline cell. About 5 minutes. It must give about 2.80 stages. It writes the archive (about 20,000 rows) and the baseline report.
4. **Step 3** noise cell. A few minutes on a GPU. It saves the matched temperature for the run mode `temp`.
5. Set `QMODE` and `SEED`, run the settings and prepare cells, run the **run** cell. The plan is 5 modes (`control`, `q8`, `q4`, `gauss`, `temp`) times 2 seeds (0 and 1), 20 updates each, validation every 5 updates on 45 games.
6. After a run, stop it, run the cleanup cell, run the **final validation** cell (135 games, exact weights).

## The maps are the maps of the original GRPO run

All 10 runs play the same training maps, in the same order, as your original GRPO run of the 5M model (`hs32_g10_lr1e-05`). The environment takes the train maps from the `train` list of `split.json`, shuffles them with `random.Random(env.seed)` and plays 8 maps per update. The notebook keeps `env.seed=0` in every run, so the maps of update k are the same in all modes and seeds and in the original run (`tests/test_same_maps.py` checks the sequence). The validation maps are the 15 maps of the `val` list and do not depend on any seed. The two seeds of the plan (`SEED` 0 and 1) differ in the sampling seed of vLLM and in the seed of the sampler noise only, not in the maps.

## Kaggle "Save and Run All"

A commit runs every cell in order, nobody presses stop. The settings cell has the switches `RUN_STEP1`, `RUN_STEP3` and `RUN_FINAL`. They are on when `MODE == "real"` and off in smoke and stress, so a smoke or stress commit goes straight to the run cell. A commit makes one run (`COMMIT = 0`, set `QMODE` and `SEED` in the settings cell) or a list of 2 or 3 runs (`COMMIT = 1` to `4`).

The 10 runs of the plan are in 4 commits (`PLAN` in the settings cell).

| COMMIT | runs (QMODE, SEED) | extra |
|---|---|---|
| 1 | control 0, q8 0, q4 0 | also step 1 and step 3, save the output as a dataset |
| 2 | gauss 0, temp 0 | needs the dataset of commit 1 as input (matched_temperature.json) |
| 3 | control 1, q8 1, q4 1 | same input |
| 4 | gauss 1, temp 1 | same input |

How a commit with several runs works. The cells of the notebook make the first run. The last cell (`run_list.py`) then makes the other runs, each with the settings, data, prepare, run, export, cleanup and final validation cells again. It takes the texts of the cells from the history of the notebook, so your edits apply to all runs. A run that fails is reported and the next one starts. Before each new run the cell checks the hours left of the 12 (`SESSION_HOURS`) and skips the rest of the list when fewer than `MIN_HOURS_LEFT` (3.5) remain. The skipped runs go into a later commit with `COMMIT = 0` and their `QMODE` and `SEED`. This loop is tested with fake cells (`tests/test_run_list.py`) and not yet on Kaggle.

1. Commit with `MODE = "smoke"`, then with `MODE = "stress"`. Read the log, and the step timing table, in the commit output.
2. First real commit with `MODE = "real"` and `COMMIT = 1`. It runs step 1 (baseline, archive), step 3 (noise), then the three runs, each with its final validation. Save the output of this commit as a dataset (it holds the archive, `noise_<model>` with `matched_temperature.json`, and the run folders).
3. The commits 2 to 4 use `MODE = "real"` and `COMMIT = 2`, `3`, `4`. Steps 1 and 3 are off by themselves. The notebook finds `matched_temperature.json` in the input dataset when it needs it (mode `temp`).
4. A commit ends by itself after its runs, each with the 20 updates, the export, the cleanup and the final validation. A commit can run at most 12 hours and the weekly GPU quota is limited. An estimate is about 2 to 2.5 hours per run with the fast runner, not measured, so a commit of 3 runs needs about 7 to 8 hours plus step 1 and step 3 in commit 1.
5. After the commits, download the outputs and run `analyze_study.py` on the run folders.

## Library cases, the noise schedule and the seed of the order (added 2026-12-04)

**Library backends** (`lib_backends.py`, tests in `tests/test_lib_backends.py`). The rounding can be done by libraries. `torchao` (`IntxFakeQuantizer`, 2 to 8 bits, per channel or groups, symmetric), NVIDIA Model Optimizer (`mo_`, INT8 weight only, INT4 blocks, FP8 2D blocks) and plain PyTorch (`tn_`, `torch.fake_quantize_per_channel_affine` and the float8 dtypes). The libraries are imported when first used. The FP4 formats of Model Optimizer need a CUDA device and are not included. Case names. `ao_int3_g64e` is torchao, 3 bits, groups of 64, token table included (`e`). `pc` is one scale per channel, `_emb` only the token table, `_mlp` only the MLP weights, `_attn` only the attention weights. Every case has a Gaussian control `gauss_<case>` with the same per-tensor error. `python -c "import quant_sampler as qs; print(qs.LIB_CASES)"` lists the 33 cases. A group that does not divide the row (96 columns, groups of 64) is handled by padding the row with zeros, as the own code does.

**Choosing cases before any training.** `run_lib_sweep.py --out NEWFOLDER --cases all` measures every case on the archive of step 1 (log-ratio spread, KL, entropy, argmax changes, and since 2026-12-04 the entropy and the non-greedy probability mass on the action tokens), without training and without overwriting anything (the output folder must be new). The cases for the GRPO runs are picked from these numbers with a rule fixed in advance, see the report of the sweep.

**Noise schedule.** `QSAMPLER=sched:caseA@0,caseB@8,off@14` uses caseA for the first 8 updates, caseB for the next 6 and no noise afterwards. The number is the policy version, the number of finished updates. In the settings cell use a name from `SCHEDULES` as QMODE.

**The second seed.** The runs of seed 1 made with the vLLM seed (`SEED_KIND = "vllm"`) started from a broken policy. The default is now `SEED_KIND = "order"`. SEED changes `env.seed`, which only shuffles the ORDER of the training maps (the same maps, the validation maps never change, `tests/test_same_maps.py` checks it), and the seed of the sampler noise. SEED 0 is unchanged, so the earlier runs stay valid and comparable.

**Library installation on Kaggle.** The environment cell installs `torchao==0.13.0` without dependencies (the release for torch 2.8, the torch of vLLM 0.11.0) and the settings cell runs a pre-flight of the chosen case in the python of verl-agent, so a missing library stops the run in a few minutes. Checked here with torchao 0.13.0 and 0.18.0 on torch 2.14 (CPU), not on Kaggle.

## Seed check (`kaggle_seed_check.ipynb`)

The runs of seed 1 (`+actor_rollout_ref.rollout.seed=1`) started from a policy that behaved very differently at update 0 from the runs of seed 0 (0.07 stages against 2.60, answers of 3.5 tokens against 12.2) with the same start weights. The notebook `kaggle_seed_check.ipynb` validates the start model once for each vLLM seed 0 to 7 (45 games each, about one hour, nothing is trained) and prints a table with the mean stages, team return, answer length, share of short answers, share of the most common answer and minus the mean log-probability of the sampled tokens (about the entropy when the sampling is right). Use Save and Run All with the same inputs as the GRPO notebook. It is built by `make_fast_notebook.py` together with the GRPO notebook. The cell is tested in a dry run (`tests/test_notebook_fast.py`), the Kaggle part is not tested.

## What changed in verl-agent and why

The timings are the medians of the 14,724 worker calls of your classic 5M run (two GPU workers, one call per game step, 7,362 steps).

| Patch group | Classic cost per game step | Fast version |
|---|---|---|
| Weights copied into vLLM, wake up and sleep around every generation | wake up and copy 0.08 s, sleep 0.44 s | The copy happens once per policy version. vLLM sleeps once per rollout (`rollout_release`). |
| `torch.cuda.empty_cache()` after every generation | small | Not called. |
| Tokenization of the prompts on the driver | 0.72 s, every row twice | One batched call. The rows are the same as before (tested for three truncation modes). |
| Output head (50257 x 96, 86 percent of the weights) in the learner, the old and the reference log-probability passes | all positions of a row (about 1000) | Answer positions only (at most 72). The log-probabilities and entropies are the same (tested on the real model). |
| vLLM in eager mode | 0.64 s per step for generation | CUDA graphs are switched on by `CUDA_GRAPHS` (not tested on a T4). |
| Micro batches | 16 and 32 | 64 and 64, because the logits are small now. |

An estimate, not a measurement. The classic update took about 753 s (rollout 389 s, learning 320 s) and a validation about 330 s. The patches remove about 0.5 s of sleep and wake up and about 0.5 s of tokenization per game step, so a rollout of 150 steps should lose roughly 150 s, and the learning step should become several times shorter. If this holds, an update takes about 6 minutes and the 10 runs about 20 to 25 hours instead of 46. Run the stress mode and read the table of the step timing to see the real numbers.

Not done on purpose. Overlapping the games with the generation (the games take 0.58 s per step on the CPU while the GPU waits) needs a rewrite of the rollout loop and a split of the batch into two halves. The risk of a wrong trajectory order is high, so it is left as a later step.

## One setting for all 10 runs

`TIS` must have the same value in all 10 runs, otherwise the comparison mixes the noise effect with the TIS effect. The mode `temp` with `LEARNER_T = "exact"` is biased without TIS, so use `TIS = True` in all 10 runs if you use `temp` with `exact` (the control then has weights near 1). The default of the settings cell is `True`. If the model folder of your dataset starts with "ckpt" or "export", the search of the start model skips it, set `MODEL_DIR_OVERRIDE` in the model cell.

## The sampler noise

`QSAMPLER` chooses it (the notebook sets it from `QMODE`). The noise is applied to the weights on their way into vLLM, so the learner keeps the exact weights and the vLLM copy is the sampler. The seed of the noise changes with every policy version and is the same in every process.

| `QMODE` | `QSAMPLER` | Meaning |
|---|---|---|
| `control` | `off` | No noise. |
| `q8`, `q4` | `int8`, `int4g64` | INT8 per channel, INT4 in groups of 64, block weights only. |
| `q8e`, `q4e` | `int8e`, `int4g64e` | The same, and the token table (the tied head) too. |
| `q4m` | `int4g64m` | INT4 with the 6 most sensitive tensors of your homework kept at 8 bits. |
| `gauss` | `gauss_int4g64` | Gaussian noise with the RMS error of the INT4 quantization per tensor. |
| `temp` | `temp` | No weight noise, a higher sampling temperature with the same mean entropy as `q4`. |

In the mode `temp` the setting `LEARNER_T` (`QSAMPLER_LEARNER_T`) decides what the learner does. `exact` (the default of the notebook) trains the exact policy at temperature 1 while vLLM samples at the matched temperature, so the temperature acts as sampler noise like the quantization does. `tempered` is the classic verl-agent behavior, the learner divides its logits by the same temperature. Without TIS the `exact` mode is a biased estimator (the tokens come from the hot sampler, the gradient is that of the exact policy), so run it with `TIS = True`.

Validation uses the exact weights (`QSAMPLER_VALIDATE=clean`), so it measures the policy and not the noise. `TIS = True` turns on truncated importance sampling, which corrects the difference between the sampler and the learner. Each update logs `qsampler/logrho_*`, `qsampler/kl_sampler_learner_k3` and a histogram of log rho in `logrho_hist.jsonl`.

## Tests

Run them with the project Python. `--verl-clone` is an unpatched checkout of verl-agent commit `20bd331b...`.

```bash
cd C:\Users\allle\Desktop\proposals\experiment_results\grpo_fast
python tests/test_quant_sampler.py
python tests/test_archive_io.py
python tests/test_measure_noise.py
python tests/test_hook.py --verl-clone DIR
python tests/test_patch_fast.py --verl-clone DIR
python tests/test_notebook_fast.py --verl-clone DIR
python tests/test_cell_progress.py
python tests/test_manager_games.py
python tests/test_analyze_study.py
```

What they prove and what they do not. They prove that the patches apply, that the patched sharding manager copies the weights once per version and sleeps once, that the sliced head and the batched tokenization give the same numbers as the classic code, that the notebook builds a valid command for every mode, and that every hydra override is a key of the config of verl-agent. They do not run vLLM, ray, FSDP or a GPU, so the first run on Kaggle is the real test. Run the smoke and the stress mode first.

## Step 6, the analysis

`study_criteria.json` holds the success criteria and must stay unchanged after the first run starts (the report stores its hash and warns if the file is newer than the runs). `analyze_study.py` reads the run folders and writes `report.md`, `summary.json` and five figures (stage curves, entropy curves, log rho histogram, entropy against gain with labeled axes, difference to the control per map).

```
python analyze_study.py --runs DIR_WITH_THE_RUN_FOLDERS --baseline DIR_BASELINE --noise DIR_NOISE --out OUT
```

The intervals over the 15 maps need the outcome of each game. The fast notebook therefore writes `games.csv` (one line per game with the map seed) next to `stats.csv`, by a change of the manager text that is made while the notebook is built (`manager_games.py`, the classic files are untouched). The final validation of each run must be run for every run, because the primary metric comes from it. Verdicts are helps, breaks, hurts_slightly or no_clear_effect, with the rules written in the criteria file. The script is tested on made-up runs with known effects (`tests/test_analyze_study.py`), not on real data yet.

## Risks to know

1. CUDA graphs with vLLM 0.11 on a T4 are untested. The switch `CUDA_GRAPHS` turns them off.
2. A micro batch of 64 is an estimate. If the stress run runs out of memory, lower `MICRO_BATCH` and `LOGPROB_MICRO_BATCH` in the settings cell.
3. The speed numbers above are estimates.
4. `QSAMPLER_VALIDATE=clean` means a validation after a noisy rollout copies the exact weights for the validation and then the noisy copy again for the next training rollout (a few seconds each).
5. The step 3 numbers measure the noise on teacher-forced answers of the archive. Under GRPO the sampler samples its own answers, so the real effect on exploration is what the runs show.
