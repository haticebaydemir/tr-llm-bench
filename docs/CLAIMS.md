# Claim–evidence matrix

Every claim the README, blog and paper make, with the experiment behind it, the result file, the
command that rebuilds the number, the commit that holds the data, and the limit of the claim.
A row without a result file in the repository is a claim the repository cannot yet support.
Status as of commit `1fbfc9f` (6 December 2026).

**Status:** *observed* = measured in this setup · *interpreted* = consistent with the data, not
tested directly · *gap* = evidence missing or weaker than the wording.

## Tokenizer

| # | Claim | Evidence (file · command · commit) | Limit | Status |
|---|---|---|---|---|
| T1 | The same content costs 0.64× to 2.21× the English tokens in Turkish, depending on the tokenizer | `tokenizer_tax.csv`, `tokenizer_langs.csv` · `trbench.tokenizer_tax.langs` · 93acff8 | FLORES+ (2,009 sentences, news/travel/wiki style); 17 tokenizers, 13 independent | observed |
| T2 | 13 of 17 tokenizers are independent; Llama-3.1/Cosmos-TR, Qwen2.5/Qwen3, Phi-4-mini/gpt-oss, Ministral/Mistral-Nemo give identical counts | `tokenizer_counts.csv.gz` · `trbench.tokenizer_tax.distribution` · 0a570fd | — | observed |
| T3 | In 11 of 13 tokenizers Turkish is cheaper than Finnish and Hungarian (TR / mean(FI, HU) 0.40–0.93); only Mistral-7B (1.10) and DeepSeek-V3 (1.06) are above 1 | same as T2 | Three agglutinative languages only | observed |
| T4 | No significant link between vocabulary size and the tax (Spearman −0.28, permutation p = 0.36; vs TR / mean(FI, HU) −0.16, p = 0.60; n = 13) | same as T2 · `trbench.tokenizer_tax.distribution` | n = 13; no correlation found, which does not prove there is none | observed |
| T5 | The cost depends on how much Turkish the tokenizer saw in training | T3 + T4; Kumru (Turkish-focused) 0.64 | Training mixtures are not published for most tokenizers | interpreted |
| T6 | The tax falls slightly with sentence length (Mistral-7B 2.35 → 2.08) | same as T2 | Cause (names, numbers in short sentences) not tested | observed, cause interpreted |
| T7 | The result does not depend on one part of the corpus (dev vs devtest differ by ≤ 0.018) | same as T2 | Same corpus, same domains | observed |
| T8 | The same tokenizer file gives 1.09–1.10 (fast) and 1.12 (slow) for Trendyol across transformers 4.36–4.57 | `tokenizer_trendyol.csv` · `trbench.tokenizer_tax.trendyol_versions` · `scripts/trendyol_versions.bat` / `.sh` | Same revision 948c5c1; fast 1.090 up to 4.42, 1.096 from 4.44; slow 1.121 in all eight versions. The earlier 1.22 is not reproduced by any tested version, so its cause is unknown (not a library-version effect) | observed for 1.09–1.12; 1.22 unexplained, not used |

## Serving (V100, ~8 GB budget)

| # | Claim | Evidence | Limit | Status |
|---|---|---|---|---|
| S1 | Raw speed is similar across 7 models (95–109 tok/s at 8 requests); Turkish content speed is 44–100 content tok/s with the prompt cache off | `gpu_llamacpp_cold.jsonl` · `trbench.eval.gpu_report` · 2434155 | llama.cpp Q4_K_M, shared V100, c = 1/4/8, 3 repeats | observed |
| S2 | Cost per Turkish word differs 2.3× between models | same as S1 | Derived from S1 and T1 | observed |
| S3 | Prompt caching inflated earlier TTFT and llama.cpp throughput (+15–35% tok/s) | `gpu_llamacpp_cache.jsonl` · b2cb2b5; `gpu_6d_mnbt.jsonl` · b7d3cd9 | Mistral-7B only | observed |
| S4 | With the cache off, Turkish TTFT is 1.4–1.7× English on vLLM and 1.3–1.5× on llama.cpp (Mistral-7B, 4–8 requests) | `gpu_6d_mnbt.jsonl`, `gpu_llamacpp_cold.jsonl` · `trbench.eval.queue_report` | One model, 8 GB budget, closed-loop load | observed |
| S5 | At equal token counts (300) the TR/EN TTFT difference disappears | `gpu_6d_mnbt.jsonl` · b7d3cd9 | One model, one length | observed |
| S6 | Neither queueing, preemption nor the per-step prompt budget (2048) explains S4 | `gpu_6d.jsonl` (4f35790), `gpu_6d_mnbt.jsonl` (b7d3cd9) | Mechanism of S4 is therefore token count alone; not tested beyond 8 requests | observed |
| S7 | With caches on, vLLM serves Turkish 33–41% faster than llama.cpp at 4 requests; at 8 requests Turkish loses that advantage | `gpu_vllm_upstream.jsonl` · d782e6e | Caches on (README 2b first table); different 4-bit formats (AWQ/GPTQ vs Q4_K_M), so not a pure engine comparison; eager mode | observed, scope narrow |
| S8 | An 8,192-token reference window holds 3,710–7,475 English tokens' worth of Turkish; prefill up to 2.5× longer; decode 0–7% slower | `gpu_context.jsonl` · `trbench.eval.context_tax` · f79d584 | llama-bench, Q4_K_M, 3 repeats, synthetic tokens at matched lengths (not parallel text); prefill is single-request llama-bench time (served TTFT on real text: S9); KV is estimated fp16; Gemma-2-9B only at 1,024 | observed |
| S9 | On real parallel text (FLORES+, same sentence range) the TR/EN prompt-token ratio matches the tokenizer tax, and served TTFT grows with it: 1.2–1.7× for most models, 2.2–2.5× for Mistral-7B at ~1K–4K tokens | `gpu_9_realtext.jsonl` · `trbench.eval.phase9_report realtext` · 7132095 | llama-server, Q4_K_M, c = 1, cache off, 8 documents × 3 repeats; shared GPU (one disturbed English repeat for Cosmos ~1K, README 2d++ ¹); Trendyol ~1K TTFT ratio (1.22 vs token 1.09) unexplained; Gemma only ~1K | observed |
| S10 | Under open-loop load with real ~1K documents and identical arrival times, Turkish saturates at less than half the load of English (TR queues at 0.1 req/s, EN median TTFT stays under 2 s up to 0.2, with 2 of 5 repeats at 3.1–3.6 s); TR output stalls at ~15–18 tok/s vs 58 for EN, through KV preemption (up to ~110 per run, EN 0) | `gpu_9_openloop.jsonl` · `trbench.eval.phase9_report openloop` · 7132095, c047344, 586b3c2 | One model (Mistral-7B GPTQ), vLLM 0.18.1, KV room ~9,600 tokens on a shared GPU, 256 output tokens; 3–5 repeats (EN at 0.4: 4, fifth run stopped); TR p95 > EN p95 in 18 / 18 paired runs; absolute knee depends on KV room | observed |
| S11 | With short prompts (30 EN / 57 TR tokens) language has no clear effect on open-loop TTFT | same as S10 · b39814f | 3 repeats; at 0.6–0.8 req/s both saturated and the ratio is unstable | observed |

## Serving, second hardware (Kaggle 2×T4, not shared)

| # | Claim | Evidence | Limit | Status |
|---|---|---|---|---|
| H1 | On real parallel text the served TTFT ratio tracks the token ratio on the T4 as on the V100 (Mistral-7B 2.08 / 2.33 at ~1K / ~4K; V100 2.20 / 2.46) | `kaggle_t4_realtext.jsonl` · `phase9_report realtext --file …` · 3584c8c | 3 models (Llama-3.1, Qwen2.5, Mistral), llama.cpp Q4_K_M, c = 1, 3 repeats | observed |
| H2 | With short prompts, Turkish TTFT is 1.2–1.9× English on llama.cpp (Q4_K_M and Q8_0, within 0.04 of each other) and on vLLM TP 2 (fp16, 14B AWQ), at 1–16 requests | `kaggle_t4_llamacpp_cold.jsonl`, `kaggle_t4_llamacpp_q8.jsonl`, `kaggle_t4x2_vllm.jsonl` · `phase9_report closed --file …` · 3584c8c, 1fbfc9f | Two GPU types in total; T4 ratios at c = 1 are larger than on the V100, not interpreted | observed |
| H3 | Decode tok/s is within 8% across languages up to 8 requests; at 16 requests Turkish is 6–12% slower on vLLM | same as H2 | One exception: llama.cpp Mistral-7B at 4 requests (TR 43 vs EN 67 tok/s; same on the V100: 48 vs 74), not investigated | observed |
| H4 | With KV room for all requests (~101,000 tokens) Turkish still saturates first under open-loop load (TTFT p50 1.6 s vs 0.5 s at 0.4 req/s; output levels off at ~105 vs ~140 tok/s), with no preemption: the bottleneck is prefill queueing, not KV memory as in S10 | `kaggle_t4x2_openloop.jsonl` · `phase9_report openloop --file …` · 1fbfc9f; vLLM logs (KV use ≤ ~20%) | One model (Mistral-7B fp16), 2 repeats, 4 rates; mechanism read from queue and KV counters, not isolated | observed, mechanism interpreted |

## Quality

| # | Claim | Evidence | Limit | Status |
|---|---|---|---|---|
| Q1 | No Turkish-specific loss from Q8_0 / Q4_K_M weights in 7 models; losses above 3.3 (Q8_0) / 5.4 (Q4_K_M) points are excluded | `results/phase4.jsonl` · `trbench.eval.stats` · ebee503 | 242 pairs; CPU llama.cpp b12470 | observed — data: `phase4_scores.jsonl` (model answers removed, `trbench.eval.export_cpu`) |
| Q2 | Q8_0 KV cache: no change (loss ≤ 2.9 points excluded); q4_0: no consistent loss, Llama-3.1-8B the exception (+5.8 [+0.4, +11.2]) | `gpu_kvcache.jsonl` · `trbench.eval.kv_report`, `trbench.eval.stats` · dcee413 | 5 models; equivalence only defensible for q8_0 (TOST margin ±1.7–5.0) | observed |
| Q3 | Turkish accuracy ranges 48–90% across 14 models and does not follow size | `gpu_quality.jsonl` · `trbench.eval.gpu_quality_report` · afde675 | Q4_K_M, greedy, one run | observed |
| Q4 | Models fall into 3 tiers in Turkish (Holm-corrected McNemar); in English 9 models share the top tier | same as Q3 · `trbench.eval.stats` · ebee503 | Tiers overlap by construction (greedy from the top) | observed |
| Q5 | Gemma-2-9B leads in Turkish | same as Q3 | **Not significant** against Qwen3-8B (89.7% vs 81.4%, Holm) | fixed — README now says Gemma-2-9B and Qwen3-8B share the top tier |
| Q6 | The TR gap is not only a benchmark artefact: 9 of 14 models also trail on original items | `gpu_quality.jsonl` · `trbench.eval.breakdown`, `trbench.eval.contamination` · 795e141 | Public and original items test different skills | observed |
| Q7 | The gap is larger on public benchmarks, partly from translation errors and possibly contamination | same as Q6; 8 confirmed errors | Cannot separate translation, contamination and difficulty | interpreted |
| Q8 | 8 of 38 TR-wrong / EN-right items are translation errors | `TRANSLATION_ERRORS` in `analysis.py`; HF `errata.jsonl` | Only Qwen2.5-7B fp16 failures reviewed; one annotator | observed |
| Q9 | GPU and CPU give the same right/wrong result on 94–99% of items | `gpu_quality.jsonl` + `phase4.jsonl` · `trbench.eval.gpu_quality_report` | `phase4_scores.jsonl` | observed |
| Q10 | Pareto front on CPU: Gemma-2-9B, Aya-Expanse-8B, Trendyol-7B Q4_K_M | `trbench.eval.pareto` | `phase4_scores.jsonl`, `cpu_speed.jsonl` | observed |
| Q11 | Q4_K_M costs at most 1 point of Turkish accuracy in every model (README §4) | `phase4.jsonl` · `trbench.eval.stats` | Point estimate only; the excluded loss is up to 5.4 points | fixed — README §4 reworded with Q1's bound |

## Open items found by this matrix

All closed. The CPU results are published as `results/phase4_scores.jsonl` without model answers
(`response`, `raw_response`), so no third-party question text is redistributed; analyses use the
full local file when present and this file otherwise. Model tiers are on the leaderboard.
