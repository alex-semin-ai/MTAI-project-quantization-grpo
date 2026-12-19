Device cuda (Tesla T4), torch 2.8.0+cu128, batch 240, prompt 300 tokens, 32 new tokens, 10 repeats after 3 warm-up runs. Every value is mean ± std.

| case | generation (tokens/s) | quantize at a weight sync (ms) | load (ms) | peak VRAM (GB) | VRAM reserved (GB) |
|---|---|---|---|---|---|
| clean | 21258 ± 399 | 0.0 ± 0.0 | 2.4 ± 0.2 | 0.60 | 0.87 |
| ao_int3_g32 | 21330 ± 307 | 24.5 ± 1.1 | 2.3 ± 0.2 | 0.60 | 0.87 |
| ao_int3_pc_emb | 21195 ± 110 | 4.9 ± 0.1 | 2.2 ± 0.1 | 0.60 | 0.88 |
| ao_int2_g32_attn | 21049 ± 364 | 12.6 ± 0.6 | 2.2 ± 0.1 | 0.60 | 0.88 |
| ao_int2_g32_mlp | 20972 ± 263 | 13.0 ± 1.0 | 2.4 ± 0.6 | 0.60 | 0.88 |
| gauss_ao_int3_g32 | 20885 ± 105 | 36.0 ± 0.7 | 2.3 ± 0.0 | 0.60 | 0.88 |
| gauss_ao_int3_pc_emb | 20654 ± 112 | 54.1 ± 9.8 | 2.4 ± 0.1 | 0.60 | 0.88 |
| gauss_ao_int2_g32_attn | 20605 ± 96 | 17.7 ± 0.9 | 2.4 ± 0.1 | 0.60 | 0.88 |
| gauss_ao_int2_g32_mlp | 20364 ± 252 | 19.8 ± 0.6 | 2.5 ± 0.2 | 0.60 | 0.88 |
