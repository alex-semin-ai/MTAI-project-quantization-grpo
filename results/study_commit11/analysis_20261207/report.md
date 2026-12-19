# Sampler quantization as exploration noise, results of the GRPO runs

Written by analyze_study.py on 2026-12-07 10:00. Criteria file study_criteria.json, sha256 `b041f49b9512cef1...` (fixed before the runs).


## Answer in short

- Noise helps exploration at: no quantization config (no verdict is helps)
- The noise hurts or breaks the game at: ao_int2_g32_attn (2 bits, breaks)
- Control, Gaussian weight noise of the same strength (gauss_ao_int2_g32_attn), has the verdict no_clear_effect. ao_int2_g32_attn has breaks.
- Control, higher temperature with the same entropy (temp_ao_int2_g32_attn), has the verdict no_clear_effect. ao_int2_g32_attn has breaks.

## Primary metric, final validation (135 games, exact weights)

Start model, stages: 2.733. Intervals are 95 percent, cluster bootstrap over the 15 validation maps (10000 resamples), per map the games of both seeds are averaged first, the difference to the control is taken per map.

| mode | bits | seeds | final stages | interval | difference to control | interval of the difference | verdict | mean entropy | entropy vs control |
|---|---|---|---|---|---|---|---|---|---|
| control | 16 | 0 | 3.163 | [2.837, 3.519] | n/a | [n/a, n/a] | reference | 0.9152 | 0.0 % |
| q8 | 8 | 0 | 3.096 | [2.741, 3.452] | -0.067 | [-0.281, 0.133] | no_clear_effect | 0.8605 | -6.0 % |
| q4 | 4 | 0 | 3.237 | [3.007, 3.452] | 0.074 | [-0.215, 0.370] | no_clear_effect | 0.8924 | -2.5 % |
| ao_int2_g32_attn | 2 | 0 | 2.756 | [2.489, 3.052] | -0.407 | [-0.630, -0.193] | breaks (explores more) | 1.4465 | 58.1 % |
| gauss_ao_int2_g32_attn |  | 0 | 3.148 | [2.793, 3.482] | -0.015 | [-0.363, 0.311] | no_clear_effect (explores more) | 1.0568 | 15.5 % |
| temp_ao_int2_g32_attn |  | 0 | 2.941 | [2.578, 3.296] | -0.222 | [-0.467, 0.030] | no_clear_effect (explores more) | 1.0323 | 12.8 % |

Rules of the verdict (fixed in advance)

- helps. the lower end of the interval of (mode minus control) is above 0 and the difference is at least min_gain_stages
- breaks. the upper end of the interval is below 0 and the difference is at most minus break_loss_stages
- hurts_slightly. the upper end of the interval is below 0 but the loss is smaller than break_loss_stages
- no_clear_effect. everything else, the interval contains 0 or the gain is below min_gain_stages
- explores_more. the mean training entropy over the 20 updates is at least entropy_increase_rel (relative) above the control

## Validation every 5 updates (45 games, mean of the seeds)

| mode | update 0 | update 5 | update 10 | update 15 | update 20 |
|---|---|---|---|---|---|
| control | 2.60 | 3.18 | 3.11 | 3.27 | 3.53 |
| q8 | 2.60 | 2.76 | 3.16 | 3.02 | 3.53 |
| q4 | 2.60 | 2.96 | 2.98 | 2.87 | 3.16 |
| ao_int2_g32_attn | 2.73 | 2.89 | 2.80 | 2.76 | 2.64 |
| gauss_ao_int2_g32_attn | 2.60 | 3.07 | 2.96 | 2.96 | 2.96 |
| temp_ao_int2_g32_attn | 2.60 | 3.07 | 3.36 | 2.76 | 3.00 |

## Training diagnostics (mean over the updates and seeds)

| run | entropy | KL to the start model | share of clipped tokens | log rho std | KL(sampler to learner) k3 | share of rho above C | tokens with non finite log-prob | answer length | return spread in a group | share of groups without spread |
|---|---|---|---|---|---|---|---|---|---|---|
| ao_int2_g32_attn s0 | 1.4465 | 0.02090 | 0.0018 | 0.6157 | 0.15315 | 0.0357 | 0.0 | 27.8 | 1.471 | 0.000 |
| control s0 | 0.9152 | 0.00705 | 0.0004 | 0.0020 | 0.00000 | 0.0000 | 0.0 | 11.5 | n/a | n/a |
| gauss_ao_int2_g32_attn s0 | 1.0568 | 0.01085 | 0.0012 | 0.4050 | 0.06775 | 0.0179 | 0.0 | 14.5 | 2.240 | 0.000 |
| q4 s0 | 0.8924 | 0.00760 | 0.0006 | 0.1109 | 0.00600 | 0.0000 | 0.0 | 11.1 | n/a | n/a |
| q8 s0 | 0.8605 | 0.00715 | 0.0005 | 0.0066 | 0.00000 | 0.0000 | 0.0 | 11.5 | n/a | n/a |
| temp_ao_int2_g32_attn s0 | 1.0323 | 0.00925 | 0.0005 | 0.0716 | 0.00225 | 0.0000 | 0.0 | 13.9 | 2.711 | 0.000 |

## Noise without training (step 3), for reference

| config | variant | T | logrho_std | kl_clean_sampler | ent_diff | argmax_changed | action_argmax_agree |
|---|---|---|---|---|---|---|---|
| int8 | quant | 1.0 | 0.006189157571026157 | 1.908976147137252e-05 | 0.00033820553164169877 | 0.0019712015275783028 | 0.9985877805856994 |
| int8 | gauss | 1.0 | 0.006139848092177393 | 1.8787559541612745e-05 | -8.825746928026332e-05 | 0.0018532312204302623 | 0.998835538377682 |
| int8 | temp | 1.0002064370547945 | 0.0002643476358939047 | 4.0333877453452424e-08 | 0.00033814584549492357 | 0.0 | 1.0 |
| int4g64 | quant | 1.0 | 0.11194653442856212 | 0.006281746434699749 | 0.0044370606762887295 | 0.03698369129091066 | 0.9806253406669639 |
| int4g64 | gauss | 1.0 | 0.09946575365996912 | 0.0048992699303222 | 0.0030388057712373608 | 0.03138147344913628 | 0.9810052359480039 |
| int4g64 | temp | 1.0026995527157536 | 0.003447956304126824 | 6.036954269014491e-06 | 0.004435855613047474 | 0.0 | 1.0 |
| int8e | quant | 1.0 | 0.010030112089056081 | 5.069598733902211e-05 | 0.000667334776755541 | 0.003172852563179272 | 0.9979188345473465 |
| int8e | gauss | 1.0 | 0.05310888076327455 | 0.0014158649783045875 | 0.0023845444764709193 | 0.0229973511550802 | 0.9640998959417274 |
| int8e | temp | 1.000407220817232 | 0.000521290083758435 | 1.4647787273913975e-07 | 0.0006671274457768568 | 0.0 | 1.0 |
| int4g64e | quant | 1.0 | 0.1878363882458178 | 0.0171260321210255 | 0.012009884304944705 | 0.06392207375338993 | 0.9519349883553838 |
| int4g64e | gauss | 1.0 | 1.0108056268579484 | 0.4063997715142957 | 0.19612042690113266 | 0.26440438026493934 | 0.8388831078737425 |
| int4g64e | temp | 1.0072636067420615 | 0.00923528633118431 | 4.3359684125257545e-05 | 0.012006450262853362 | 0.0 | 1.0 |

## Figures

- `curves_stages.png`
- `curves_entropy.png`
- `logrho_hist.png`
- `entropy_vs_gain.png`
- `per_map_diff.png`

## What the numbers cannot say

- One or two seeds per mode (the column `seeds` and `diff_seeds` in `summary.json` say which). The interval covers the choice of the 15 maps, not the randomness of training between seeds. The difference to the control uses only the seeds that the mode and the control both have. The seed to seed range is in `summary.json` (`run_stats`).
- Many comparisons. This report has 5 verdicts, each with its own 95 percent interval and no correction for the number of tests. With that many, one false 'helps' is not unlikely. A mode counts as a finding only if it also holds on a second seed or a repeat, and the controls (Gaussian noise, temperature) say what the gain is due to. The verdicts of a control and of its case are each taken against the plain control, they are not a test of the case against its control. Equal labels do not prove equal effects.
- 20 updates is short. A verdict of no_clear_effect means the study had no power for the size of effect in the criteria, not that there is no effect.
- The noise measured in step 3 uses forced answers of the archive. Under GRPO the sampler produces its own answers.
