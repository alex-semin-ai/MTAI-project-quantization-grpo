# Kaggle commits 11 to 15 of the library study

Prepared on 2026-12-04. Nothing here has run on Kaggle yet. The notebook is `kaggle_grpo_fast_quant.ipynb` (rebuilt with `lib_study.json`).

## What was chosen, and how

The cases were chosen before any training run, only from the statistics of the start model (selection rule in `lib_sweep/selection_20261204/selection.md`, rule fixed before any GRPO outcome).

| role | case | what it quantizes | entropy rise | argmax changed | action argmax agree | matched temperature |
|---|---|---|---|---|---|---|
| weak | ao_int3_pc_emb | token table, 3 bits per row | 12.1 % | 9.0 % | 90.8 % | 1.0586 |
| middle | ao_int2_g32_attn | attention layers, 2 bits, groups of 32 | 9.5 % | 11.6 % | 91.9 % | 1.0469 |
| strong | ao_int2_g32_mlp | MLP layers, 2 bits, groups of 32 | 14.3 % | 13.9 % | 92.1 % | 1.0684 |

The 4 and 8 bit library cases change the entropy of the start model by less than 2 %, so they were not chosen. The 2 bit cases over all layers (ao_int2_g32 and similar) change more than 15 % of the argmax tokens, so they fall under "strong" and were not chosen either.

## Order of the commits (priority order, a stop after two still gives a first answer)

| COMMIT | runs (mode, seed) |
|---|---|
| 11 | ao_int2_g32_attn 0, gauss_ao_int2_g32_attn 0, temp_ao_int2_g32_attn 0 |
| 12 | control 1, ao_int2_g32_attn 1, gauss_ao_int2_g32_attn 1 |
| 13 | ao_int2_g32_mlp 0, gauss_ao_int2_g32_mlp 0, temp_ao_int2_g32_mlp 0 |
| 14 | temp_ao_int2_g32_attn 1, ao_int2_g32_mlp 1, gauss_ao_int2_g32_mlp 1 |
| 15 | sched_a 0, sched_b 0, ao_int3_pc_emb 0 |

The control of seed 0 is the run of 2026-11-25 and is not run again. Seed 1 uses `SEED_KIND = "order"`, so it changes only the order of the training maps (the vLLM seed 1 start policy is broken and is not used).

Schedules (policy version = number of finished updates)
- sched_a: ao_int2_g32_mlp from 0, ao_int2_g32_attn from 5, ao_int3_pc_emb from 10, no noise from 15
- sched_b: ao_int2_g32_mlp from 0, no noise from 8

## How to run one commit

1. Open `kaggle_grpo_fast_quant.ipynb` on Kaggle (GPU T4 x2, internet on for the first install).
2. Add the same inputs as in commit 1 to 4 (start model, archive, maps). See `README_FAST.md`, section "Kaggle Save and Run All".
3. In the settings cell set `MODE = "real"` and `COMMIT = 11` (then 12 to 15 in later sessions). Steps 1 and 3 stay off by themselves.
4. Before each run the settings cell runs a pre-flight on the mode of that run only (a small test matrix on the CPU, with the scope of the case). It does not test the real tensors. A failure of the real weight sync would show in the first minutes of the run, so look at the log of the first run for a few minutes. Send me the message if it fails.
5. After the commit, download the output. The export cell now puts `games.csv`, `qsampler.jsonl` and `logrho_hist.jsonl` into the zip of each run.
6. Make a new folder `experiment_results/study_commit12` and so on. Extract EACH zip into its own folder named after the zip (Windows "Extract All" does that). The zips of the final validations (`final_...zip`) have no top-level folder, so "extract here" would put several finals on top of each other. Do not overwrite the old folders. Then run `analyze_study.py --runs <folder>`.
7. Pass the folders of one commit, or of the old and new commits together, but check the notes of the report. The run `control` seed 1 of the old commit 3 (vLLM seed, broken start policy) has the same folder name as the new one of commit 12 (seed of the order). The analysis now warns when two folders have the same run name, but the safe way is to keep the old one out of `--runs`.

## What the second review changed (2026-12-06, notebook rebuilt)

- If the FIRST run of a commit fails, the other two runs now still start (before, the final validation cell stopped the notebook before the run list cell). The error is printed in the log.
- `MIN_HOURS_LEFT` is 3.5. A run takes about 2.5 hours of training (measured in commits 1 and 2) and about 2.9 hours with start-up, export and the final validation. Three runs fit in 12 hours.
- `analyze_study.py` compares a mode with the control on the seeds they both have, warns about two folders with one run name, and reports runs without a final validation. The report states that the verdicts are not corrected for many comparisons.
- Known and not changed. There is no hang guard in the run cell, a stalled run can use the rest of the 12 hours. The merge of the trained models into the zip fails in every run (`merge_exit` 1, unknown architecture `GPT2LMHeadModel`), so the zips hold stats, games and logs only. This does not affect the analysis. After a restart from a checkpoint, a schedule switches one update earlier (documented).

Commit 11 was started with the earlier notebook. Upload the rebuilt `kaggle_grpo_fast_quant.ipynb` for commit 12 and later.

## Rules that stay fixed

- `study_criteria.json` is not changed. A mode counts as "helps" only by the rules written there.
- Every setting that was run is reported, including the ones that do not help.
- With one or two seeds the smallest detectable difference is about 0.4 stages (`power_estimate.py`, assumption based), so a small gain will not be provable.
- The libraries (torchao 0.13.0 pinned without dependencies on Kaggle) were tested on CPU only. The first Kaggle commit is also the first test there.

## The archives in the output (added 2026-12-06)

The last cell of the notebook now packs the output after the first run and after every other run of the commit (the files are replaced by a fuller version), so a commit stopped by the 12 hour limit still has the archives of the finished runs. In the Output panel look for these files and download them one by one.

| file | what it holds |
|---|---|
| `results_commitNN.zip` | everything for the analysis. The logs, stats.csv, games.csv, qsampler.jsonl, log-ratio histograms, TensorBoard files and final validations of every run, `commit_info.json` (commit, runs, seeds, matched temperatures, versions) and `restore_models.py` |
| `models_commitNN_part01.zip`, `part02` and so on | the raw checkpoints of verl-agent byte for byte (the actor shards with the optimizer state and the random states), at most 450 MB per part (`PACK_MAX_MB` in the last cell) |
| `models_commitNN_manifest.json` | every part and every file with its size and sha256 |
| `restore_models.py` | puts the files back and checks them |

How to restore the models exactly as they were in the GRPO run. Download ALL the `models_commitNN_part*.zip` into one folder (keep the names), then run the following with an empty output folder.

```powershell
python restore_models.py PARTS_FOLDER OUT_FOLDER
```

It makes `OUT_FOLDER/ckpt/<run>/global_step_N/...`, the same tree as `/kaggle/working/ckpt`. It checks the size and sha256 of every file and stops if a part is missing or damaged. It never overwrites a file. A large file is cut into chunks and joined again. This was tested on made-up checkpoints with a 1 MB limit (cut files, damaged part, missing part), not yet on Kaggle. If you send me the parts I can restore them the same way and a run can resume from the restored `ckpt/<run>`.

## PLAN CHANGE of 2026-12-07 (after the analysis of commit 11). This replaces the table "Order of the commits" above.

Commit 11 result. ao_int2_g32_attn breaks (-0.41 stages against the control, entropy +58 percent), its Gaussian and temperature controls show no clear effect. The 2-bit cases are too strong, so the commits 12 to 14 use weaker cases. The old plan is kept in `lib_study.json` under `plan2_v1_20261204`, a copy of the old file is in `backup_before_plan2_20261207/`. `study_criteria.json` is unchanged. Every run of the study, also commit 11 and the failed ones, is reported.

| COMMIT | runs (mode, seed) | note |
|---|---|---|
| 12 | control 1, ao_int3_pc_emb 0, gauss_ao_int3_pc_emb 0 | control with the seed of the order, medium case (3 bit token table), its Gaussian control |
| 13 | ao_int3_g32 0, gauss_ao_int3_g32 0, temp_ao_int3_pc_emb 0 | second case (3 bit, groups of 32, all layers, weak in the sweep), its Gaussian control, temperature control of the first case |
| 14 | ao_int3_pc_emb 1, gauss_ao_int3_pc_emb 1, ao_int3_g32 1 | TENTATIVE seed 1 repeats, decide after the commits 12 and 13 |

The notebook `kaggle_grpo_fast_quant.ipynb` was rebuilt with this plan. Upload the new file for commit 12.

## EXPLORATION LOGGING added 2026-12-09 (for the commits 13 and later, the notebook was rebuilt)

Nothing in the training changes. All of it only reads the batch and the games. Tests `tests/test_explore_hook.py`, `tests/test_explore_manager.py`, `tests/test_explore_metrics.py` and `tests/test_notebook_fast.py` pass. `tests/test_hook.py` could not be run on the machine of the analysis (the package transformers is missing there), run it once where it is installed.

- `qsampler_hook.py` logs per update, in run.log, `explore/action_surprisal_sampler` and `_learner` (mean of -log p of the sampled action tokens, an unbiased estimate of the action entropy of the sampler), the same for the say part, `explore/action_seq_entropy` and `explore/action_seq_distinct` (entropy and diversity of the whole action strings in the batch). With the tensor `entropys` in the batch it also logs the exact `explore/action_entropy_learner`. Switch `EXPLORE_LOG` (on with FASTRL).
- `explore_manager.py` adds `explore_games.csv` (one line per game, training and validation): entropy of the executed actions, repeat rate, invalid rate, distinct observations, the game step at which each stage was first reached. Switch `CRAFTAX_EXPLORE_FILE`. The number of distinct observations is a proxy of state coverage, check on the first run that the observation text holds no step counter, otherwise the number is close to the number of steps.
- `explore_metrics.py --runs FOLDER...` computes stage reach rates, best stage in a group, share of groups with a learning signal and the columns above per update, from games.csv, explore_games.csv and run.log. It already works on the runs of commits 11 and 12 (their games.csv has the TRAINING games), the runs of the commits 1 to 4 have no training games.
- Not logged. The exact action entropy of the learner needs `entropys` in the batch at the hook, this is not checked against the pinned verl-agent (the clone is not on this machine). The surprisal estimate does not need it.

### Second part of the exploration logging (2026-12-09), the four measures asked for

- STATE COVERAGE and ENTROPY OF VISITED STATES. `explore_host.py` (patch of host.py, applied at notebook build, tests/test_explore_host.py) adds the position and the inventory of every alive agent, read from the status line of the prompt. `explore_manager.py` writes per game `n_cells`, `cell_entropy` (entropy of the visits over the map cells, where the agents go), `n_states` (joint states) and the visit counts per cell (`cell_counts`).
- TRAJECTORY DIVERSITY. The manager writes the team action sequence of every game (`joint_seq`, one crc32 code per step). `explore_metrics.py` computes for the games of one map `distinct_traj_share` and the mean normalized edit distance `traj_edit_distance`, and `group_cells`, `group_cell_entropy` (the cells covered by all games of the map together).
- FIRST TIME EVENTS. `first_step_stage1..9` (already before), `n_item_types` and `first_items` (the game step of the first wood, stone, coal, iron, diamond, pickaxe levels 1 to 3 and sword), per game. `explore_metrics.py` gives `first_item_X` and `reach_item_X`.
- Not tested on the real game engine. The tests use a script in place of the engine, so check the first rollout of commit 13 for filled state columns (n_cells > 0). The position is read as the cell number of the prompt (pos=(r,c)), assumed to be the absolute map cell.

## SPEED AND MEMORY BENCHMARK added 2026-12-11 (commits 13 and 14)

A new cell sits after step 3 and before the GRPO run. It runs `bench_speed.py` only when `COMMIT` is 13 or 14 in the real mode (`RUN_BENCH` in the settings cell), on the notebook GPU (a Kaggle T4) while the GPU is free.

- Cases: the clean model, ao_int3_pc_emb, ao_int2_g32_attn, ao_int2_g32_mlp and the gauss_ control of each. Batch 240, prompts of 300 tokens, 32 new tokens, fp16, 3 warm-up runs and 10 repeats.
- Measured per case, as mean and standard deviation: generation speed (tokens per second), the cost of one weight sync (quantization and load, milliseconds), and the peak GPU memory of the generation.
- It takes a few minutes. It can never stop the commit. If it fails, the cell prints `THE SPEED BENCHMARK FAILED, THE GRPO RUN GOES ON WITHOUT IT` and the training starts as usual (tested).
- The files bench_speed.csv, bench_speed.json, bench_speed.md and bench_speed_log.txt go into the run folder and into the zip of the run (the export cell lists them).
- Using the numbers: unpack the zip, copy bench_speed.json of the commit into `grpo_fast/bench_out/`, and rebuild the deck. Slide 13 reads that file and fills the speed and weight-sync cells. The deck must say these are T4 numbers. The same script runs on a server, see the head of `bench_speed.py`.
- Peak GPU memory of the INT2 on MLP training run comes from `resources.csv` of commit 13, as for every other run.
- Not yet run on Kaggle. The tests (`tests/test_bench_speed.py` and the cell tests in `tests/test_notebook_fast.py`) use a fake script for the cell and a CPU state dict for the helpers.
