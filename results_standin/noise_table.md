# Sampler noise on 2000 rows, 20706 response tokens (4088 action tokens)

Model ../artifacts/models/gpt2_5m_start. Archive results_standin/stand_in_test_4000.npz. Gauss rows are the mean over 3 seeds.

## Table 1. Change of the log probability of the stored token

| config | variant | T | logrho_mean | logrho_std | logrho_p5 | logrho_p50 | logrho_p95 | logrho_maxabs | share_abs_logrho_gt_0.05 | pilot_dce_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| int8 | quant | 1.0000 | 0.0000 | 0.0057 | -0.0084 | 0.0000 | 0.0088 | 0.0640 | 0.0001 | 0.0062 |
| int8 | gauss | 1.0000 | 0.0000 +- 0.0000 | 0.0057 +- 0.0000 | -0.0085 +- 0.0002 | 0.0000 +- 0.0000 | 0.0085 +- 0.0002 | 0.0794 +- 0.0090 | 0.0002 +- 0.0000 |  |
| int8 | temp | 1.0002 | -0.0000 | 0.0002 | -0.0002 | -0.0000 | 0.0003 | 0.0030 | 0.0000 |  |
| int4g64 | quant | 1.0000 | -0.0074 | 0.1014 | -0.1712 | -0.0000 | 0.1378 | 1.0347 | 0.2825 | 1.9740 |
| int4g64 | gauss | 1.0000 | -0.0044 +- 0.0004 | 0.0929 +- 0.0016 | -0.1477 +- 0.0057 | -0.0000 +- 0.0000 | 0.1271 +- 0.0046 | 1.3875 +- 0.4924 | 0.2721 +- 0.0101 |  |
| int4g64 | temp | 1.0049 | -0.0003 | 0.0053 | -0.0055 | -0.0007 | 0.0078 | 0.0871 | 0.0009 |  |
| int8e | quant | 1.0000 | -0.0000 | 0.0097 | -0.0141 | -0.0000 | 0.0152 | 0.1731 | 0.0029 | 0.0062 |
| int8e | gauss | 1.0000 | -0.0014 +- 0.0003 | 0.0504 +- 0.0033 | -0.0861 +- 0.0096 | -0.0000 +- 0.0000 | 0.0802 +- 0.0075 | 0.5309 +- 0.1119 | 0.1858 +- 0.0088 |  |
| int8e | temp | 1.0004 | -0.0000 | 0.0004 | -0.0004 | -0.0001 | 0.0006 | 0.0067 | 0.0000 |  |
| int4g64e | quant | 1.0000 | -0.0142 | 0.1716 | -0.3028 | -0.0000 | 0.2370 | 1.8603 | 0.3800 | 1.9740 |
| int4g64e | gauss | 1.0000 | -0.4020 +- 0.0399 | 0.9816 +- 0.0506 | -2.4599 +- 0.1972 | -0.0505 +- 0.0370 | 0.6547 +- 0.0463 | 8.9870 +- 0.6040 | 0.6638 +- 0.0301 |  |
| int4g64e | temp | 1.0125 | -0.0008 | 0.0134 | -0.0142 | -0.0017 | 0.0198 | 0.2215 | 0.0142 |  |

## Table 2. Distribution distance, entropy and argmax

| config | variant | kl_clean_sampler | kl_sampler_clean | ent_clean | ent_sampler | ent_diff | argmax_changed | action_argmax_agree |
|---|---|---|---|---|---|---|---|---|
| int8 | quant | 0.000017 | 0.000017 | 0.8023 | 0.8026 | 0.0003 | 0.0017 | 0.9988 |
| int8 | gauss | 0.0000 +- 0.0000 | 0.0000 +- 0.0000 | 0.8023 +- 0.0000 | 0.8022 +- 0.0003 | -0.0001 +- 0.0003 | 0.0020 +- 0.0001 | 0.9987 +- 0.0001 |
| int8 | temp | 0.000000 | 0.000000 | 0.8023 | 0.8025 | 0.0003 | 0.0000 | 1.0000 |
| int4g64 | quant | 0.005371 | 0.005443 | 0.8023 | 0.8100 | 0.0077 | 0.0316 | 0.9834 |
| int4g64 | gauss | 0.0043 +- 0.0002 | 0.0044 +- 0.0002 | 0.8023 +- 0.0000 | 0.8049 +- 0.0040 | 0.0026 +- 0.0040 | 0.0283 +- 0.0026 | 0.9830 +- 0.0043 |
| int4g64 | temp | 0.000019 | 0.000019 | 0.8023 | 0.8100 | 0.0077 | 0.0000 | 1.0000 |
| int8e | quant | 0.000047 | 0.000047 | 0.8023 | 0.8029 | 0.0006 | 0.0027 | 0.9976 |
| int8e | gauss | 0.0013 +- 0.0002 | 0.0013 +- 0.0002 | 0.8023 +- 0.0000 | 0.8048 +- 0.0036 | 0.0025 +- 0.0036 | 0.0208 +- 0.0050 | 0.9689 +- 0.0225 |
| int8e | temp | 0.000000 | 0.000000 | 0.8023 | 0.8029 | 0.0006 | 0.0000 | 1.0000 |
| int4g64e | quant | 0.015185 | 0.015751 | 0.8023 | 0.8223 | 0.0200 | 0.0576 | 0.9574 |
| int4g64e | gauss | 0.3894 +- 0.0420 | 0.4585 +- 0.0713 | 0.8023 +- 0.0000 | 1.0117 +- 0.0909 | 0.2094 +- 0.0909 | 0.2522 +- 0.0310 | 0.8581 +- 0.0115 |
| int4g64e | temp | 0.000123 | 0.000125 | 0.8023 | 0.8222 | 0.0199 | 0.0000 | 1.0000 |

## Legend

- **config**. name of the quantization config (see quant_sampler.NAMED)
- **variant**. quant = quantized sampler, gauss = control with Gaussian weight noise of the same strength (mean over seeds), temp = clean model at a higher temperature with the same mean entropy as the quantized sampler
- **T**. temperature of the sampler distribution, 1.0 except in the temp rows
- **n_tokens, n_action_tokens**. number of response tokens compared, and how many of them are action tokens (before the first newline)
- **log rho**. log p(sampler) minus log p(clean) of the stored token, temperature 1.0, full vocabulary. Columns logrho_mean, logrho_std, logrho_p5, logrho_p50, logrho_p95 and logrho_maxabs (largest absolute value)
- **kl_clean_sampler**. KL(clean || sampler) averaged over tokens, in nats
- **kl_sampler_clean**. KL(sampler || clean) averaged over tokens, in nats
- **ent_clean, ent_sampler, ent_diff**. mean entropy of the clean and of the other distribution, and their difference (sampler minus clean), in nats
- **share_abs_logrho_gt_0.05**. share of tokens with abs(log rho) above 0.05
- **argmax_changed**. share of tokens whose most likely token differs between clean and other (0 for temp, a temperature never moves the argmax)
- **action_argmax_agree**. share of ACTION tokens whose argmax is the same (trivially 1 for temp)
- **pilot_dce_pct**. homework pilot (PTQ homework, 5M model), change of the cross-entropy in percent when ALL layers (blocks, head, token table) are quantized to the same bit width per channel. Context only, the pilot did not use groups
- **n_seeds, *_std**. gauss rows only. Number of noise seeds and the standard deviation of each metric over them
- **temp_note**. a warning when the entropy target could not be reached with T in [1, 4]
