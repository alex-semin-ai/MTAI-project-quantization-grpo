Device cuda (Tesla T4), torch 2.8.0+cu128, batch 240, prompt 300 tokens, 32 new tokens, 10 repeats after 3 warm-up runs. Every value is mean ± std.

| case | generation (tokens/s) | quantize at a weight sync (ms) | load (ms) | peak VRAM (GB) | VRAM reserved (GB) |
|---|---|---|---|---|---|
| clean | 21578 ± 392 | 0.0 ± 0.0 | 2.1 ± 0.1 | 0.60 | 0.87 |
| ao_int3_g32 | 21804 ± 53 | 23.9 ± 1.0 | 2.2 ± 0.1 | 0.60 | 0.87 |
| ao_int3_pc_emb | 21712 ± 110 | 4.8 ± 0.0 | 2.2 ± 0.1 | 0.60 | 0.88 |
| ao_int2_g32_attn | 21411 ± 549 | 12.4 ± 0.6 | 2.2 ± 0.1 | 0.60 | 0.88 |
| ao_int2_g32_mlp | 21548 ± 182 | 12.3 ± 0.2 | 2.2 ± 0.1 | 0.60 | 0.88 |
| gauss_ao_int3_g32 | 21576 ± 93 | 36.5 ± 0.8 | 2.4 ± 0.4 | 0.60 | 0.88 |
| gauss_ao_int3_pc_emb | 21492 ± 162 | 39.8 ± 2.5 | 2.3 ± 0.2 | 0.60 | 0.88 |
| gauss_ao_int2_g32_attn | 21347 ± 368 | 17.6 ± 0.8 | 2.4 ± 0.7 | 0.60 | 0.88 |
| gauss_ao_int2_g32_mlp | 21350 ± 81 | 20.1 ± 0.4 | 2.3 ± 0.1 | 0.60 | 0.88 |
