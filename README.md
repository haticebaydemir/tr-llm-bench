# TR-LLM Bench

**English** · [Türkçe](README.tr.md)

How much does Turkish cost to serve on open LLMs, and how much quality does
quantization take away from Turkish compared with English?

**[Leaderboard](https://huggingface.co/spaces/HaticeB/tr-llm-bench)** · **[Eval set](https://huggingface.co/datasets/HaticeB/tr-llm-bench-eval)**

Everything here is measured on parallel TR/EN data with deterministic scoring
(seed 2026, no LLM judge), so the Turkish and English numbers are directly comparable.

## 1. Tokenizer tax

The same FLORES+ sentences take a different number of tokens per language.
**Tax = total Turkish tokens / total English tokens.** Fertility (tokens per word)
is not used because word lengths differ across languages.

| Tokenizer (models sharing it) | TR | FI | HU | DE | FR |
|---|---|---|---|---|---|
| Kumru-2B (Turkish-focused) | 0.64 | 1.49 | 1.69 | 1.48 | 1.52 |
| Trendyol-7B | 1.09–1.12 ¹ | 1.95 | 1.94 | 1.56 | 1.58 |
| Aya-Expanse-8B | 1.21 | 1.93 | 2.08 | 1.32 | 1.33 |
| Gemma-3-12B | 1.36 | 1.66 | 1.67 | 1.32 | 1.40 |
| Gemma-2-9B | 1.40 | 1.61 | 1.66 | 1.25 | 1.35 |
| Llama-3.1-8B / Cosmos-TR-Llama-8B | 1.40 | 1.98 | 2.11 | 1.58 | 1.59 |
| gpt-oss-20b / Phi-4-mini | 1.42 | 1.56 | 1.79 | 1.31 | 1.36 |
| Mistral-Nemo-12B / Ministral-8B | 1.48 | 1.65 | 1.61 | 1.30 | 1.31 |
| Qwen2.5-7B / Qwen3-8B | 1.62 | 1.97 | 2.11 | 1.55 | 1.57 |
| Granite-3.3-8B | 1.72 | 1.87 | 1.91 | 1.61 | 1.62 |
| Phi-4 | 1.92 | 1.99 | 2.14 | 1.58 | 1.59 |
| DeepSeek-V3 | 2.03 | 1.87 | 1.98 | 1.51 | 1.54 |
| Mistral-7B-v0.3 | 2.21 | 2.01 | 2.00 | 1.58 | 1.59 |

Tokens relative to English (English = 1.0) on the same 2,009 sentences. 95% bootstrap intervals
(resampling sentences, paired across languages) are in `results/tokenizer_langs.csv`;
per-sentence token counts (numbers only, no text) in `results/tokenizer_counts.csv.gz`.

A 1.62 tax means the same Turkish content costs 62% more tokens: more latency,
less effective context and lower content throughput. Trendyol's Turkish vocabulary
extension (32,768 → 44,312 tokens) cuts the tax to 1.10, the lowest of the general models.

**The cost is not specific to Turkish.** Turkish needs fewer tokens than the other two
agglutinative languages, Finnish and Hungarian, in 11 of 13 distinct tokenizers (no interval overlaps);
the exceptions are Mistral-7B-v0.3 and DeepSeek-V3. Against German and French the picture is mixed.
This points to the tokenizer's training data rather than morphology alone: a Turkish-focused
tokenizer (Kumru) makes Turkish *cheaper* than English.

¹ *Same tokenizer files (repo unchanged since June 2024), different libraries:* the fast tokenizer in
transformers 4.44–4.57 gives 1.10 (4.36–4.42: 1.09), the SentencePiece (slow) tokenizer 1.12 in every
version tested (eight releases, 4.36–4.57). An earlier run gave 1.22; no tested library version reproduces it,
so it is treated as an unexplained historical value, not a library effect. On the eval prompts, llama.cpp's tokenizer (which served the model in section 2)
gives 1.10 while transformers on the server gives 1.16 for the same text, so serving numbers use 1.10. Every tokenizer row now records the repo commit, tokenizer class and
library versions. All other tokenizers reproduced exactly.

![Turkish vs other languages](docs/tokenizer_langs.png)

![Tokenizer tax](docs/tokenizer_tax_en.png)

## 2. Serving performance on a shared V100

Load tests use fixed output length (`min_tokens` + `ignore_eos`, 256 tokens) and streaming TTFT.
Raw tok/s is reported together with **content throughput = tok/s ÷ tax**,
because Turkish tokens carry less content than English ones.

The GPU was shared with a production service. The benchmark ran on one V100 within a budget of
about 8 GB, under a guard that stops it if the other GPUs or the service are disturbed. Peak total
memory on that GPU, service included, stayed at 12.9 GB (planned ceiling 15.5 GB). 138 runs, 0 errors.

**Prompt-cache caveat.** Each run repeats the same prompts, and both engines cache prompts by default (vLLM's
prefix cache; llama-server's per-request `cache_prompt`), so after the first repeat the time to first token is
largely a cache hit, and llama.cpp throughput is inflated by 15–35% at 4–8 requests. Sections 2a,
2b (*Cold cache*) and 2c are measured with the cache off. The first table in 2b and the historical vLLM run in
2e were measured with it on: their TTFT values understate a cold first token (4–8× for llama.cpp). Section 2d
uses `llama-bench`, which has no prompt cache.

### 2a. Seven models, llama.cpp, Q4_K_M

Median of 3 repeats, **prompt cache off** (`cache_prompt: false` per request, `configs/gpu_llamacpp_cold.yaml`,
`results/gpu_llamacpp_cold.jsonl`), so every request pays its full prefill. Three speeds, all for Turkish output:

- **TR tok/s**: raw tokens per second, as the engine reports them.
- **TR words/s (measured)**: words actually generated per second; see note ² before using it.
- **TR content tok/s** = TR tok/s ÷ tokenizer tax: how many English-equivalent tokens of content per second.
  This is the number used for comparisons below.

Cost assumes **$1 per GPU-hour** (scale linearly to your price) at full load, with Turkish words per second
= tokens ÷ Turkish tokens per word on FLORES+.

| Model | c=1 TR tok/s | Top c | TR tok/s | EN tok/s | TR words/s (measured) ² | TR content tok/s | TTFT p50 TR (ms) | GPU 2 peak (GB) | $ per 1k TR words @ $1/h |
|---|---|---|---|---|---|---|---|---|---|
| Trendyol-7B | 35 | 8 | 109 | 110 | 50 | **100** | 3954 | 9.7 | 0.0047 |
| Aya-Expanse-8B | 31 | 8 | 95 | 97 | 43 | **78** | 3956 | 10.4 | 0.0054 |
| Cosmos-TR-Llama-8B | 33 | 8 | 102 | 107 | 46 | **73** | 4027 | 10.0 | 0.0058 |
| Llama-3.1-8B | 33 | 8 | 100 | 105 | 42 | **71** | 4324 | 12.4 | 0.0060 |
| Qwen2.5-7B | 34 | 8 | 106 | 114 | 39 | **66** | 3734 | 9.0 | 0.0066 |
| Mistral-7B-v0.3 | 34 | 8 | 97 | 112 | 29 | **44** | 4764 | 9.7 | 0.0107 |
| Gemma-2-9B | 24 | 2 | 39 | 40 | 3 | **28** | 1547 | 12.9 | 0.0152 |

² *Measured words/s is not a content measure in this setup.* Every request is forced to 256 output tokens
(`min_tokens` + `ignore_eos`), so generation continues after the model's natural answer ends, and what it
produces there is often not words. Stored samples (`python -m trbench.eval.queue_report --samples`) confirm
it: Gemma-2-9B answers, then fills the rest of the 256 tokens with newlines (4 words/s from 43 tok/s), while
Trendyol-7B keeps writing, sometimes in a loop. Use content tok/s, not measured words/s, to compare models.

![Turkish content per second on GPU](docs/gpu_content.png)

- **Same engine, same GPU, similar raw speed (95–109 tok/s at 8 concurrent requests), yet Turkish
  content per second ranges from 44 to 100.** The tokenizer, not the model size, decides how much
  Turkish a GPU-hour buys: Mistral-7B costs 2.3× as much per Turkish word as Trendyol.
- **The prompt cache had hidden part of this.** The earlier run with llama-server's default cache gave 121–130
  tok/s and 57–119 content tok/s. Turning it off costs 8–23% of Turkish throughput, the most for Mistral-7B
  (127 → 97 tok/s), the model with the highest tokenizer tax, so the spread between models widens.
- Gemma-2-9B runs at 2 concurrent requests: its KV cache (~344 KB per token) does not fit 8 in the budget.
- Trendyol's tax is taken as 1.10: the FLORES+ value with the fast tokenizer, and also what llama.cpp's own
  tokenizer (which served the model) gives on the eval prompts (see note ¹ in section 1).

### 2b. Engine comparison: vLLM vs llama.cpp (Mistral-7B, 4-bit)

Same model, same GPU, same ~8 GB budget, vLLM in eager mode (CUDA graphs need more memory than the budget):

- **llama.cpp** `b12470`, Q4_K_M.
- **vLLM, V100 build, AWQ-int4.** Upstream vLLM rejects AWQ on V100 (it requires compute capability 7.5;
  the V100 is 7.0), so this column comes from a vLLM build patched for V100 and cannot be reproduced with
  a `pip install vllm`.
- **vLLM 0.18.1 (upstream, PyPI), GPTQ-int4** (`RedHatAI/Mistral-7B-Instruct-v0.3-GPTQ-4bit`,
  `--quantization gptq`). The last upstream series that still supports the V100; anyone can reproduce
  this column (`configs/gpu_vllm_upstream_gptq.yaml`).

| Concurrency | Lang | llama.cpp tok/s | vLLM AWQ (V100 build) tok/s | vLLM 0.18.1 GPTQ tok/s | TTFT p50 llama.cpp / AWQ / GPTQ (ms) |
|---|---|---|---|---|---|
| 1 | EN | 36 | 26 | 30 | 89 / 100 / 78 |
| 1 | TR | 35 | 28 | 29 | 117 / 98 / 85 |
| 4 | EN | 85 | 100 | 114 | 218 / 170 / 220 |
| 4 | TR | 76 | 101 | 108 | 328 / 189 / 235 |
| 8 | EN | 128 | 199 | 137 | 560 / 248 / 298 |
| 8 | TR | 127 | 152 | 107 | 683 / **2482** / **2157** |

- **With caches on, llama.cpp wins for a single user, vLLM wins at 4 requests** (+33–41% Turkish with either vLLM):
  without CUDA graphs vLLM pays a per-step overhead that batching later amortizes.
- **At 8 requests under the tight budget, Turkish loses vLLM's advantage, and this holds on upstream vLLM too.**
  With upstream GPTQ, Turkish throughput (107 tok/s) even falls below llama.cpp (127).
- The vLLM TTFT values in this table were measured with the prefix cache on (see the caveat above): the 0.25–0.3 s
  English first token at 8 requests is a cache hit, while the Turkish one stays at 2.2–2.5 s (likely because its
  longer prompts do not all stay in the small cache), so the two are not comparable. Section 2c gives cold-prefill values for both languages.
- The two vLLM columns differ in both build and 4-bit format, so the gap between them (e.g. 199 vs 137 tok/s
  in English at 8 requests) is not attributable to either alone.
- Only Mistral could be compared: Llama-3.1 and Qwen2.5 AWQ did not start within the budget.
  Their 128k–152k vocabularies keep large embedding and output layers in 16-bit, so loading took
  6.5 GiB and left no room for KV cache (vLLM reported −1.01 GiB available).

#### Cold cache: Mistral-7B with the prompt cache off

The table above was measured with both engines' prompt caches on. Re-measured with the cache off
(llama.cpp: `cache_prompt: false` per request, `configs/gpu_llamacpp_nocache.yaml`; vLLM 0.18.1 GPTQ:
`--no-enable-prefix-caching`, `configs/gpu_6d_mnbt2048.yaml`), 5 repeats per cell, natural eval prompts:

| Concurrency | Lang | llama.cpp tok/s | vLLM 0.18.1 GPTQ tok/s | TTFT p50 llama.cpp / vLLM (ms) |
|---|---|---|---|---|
| 1 | EN | 35 | – | 521 / – |
| 1 | TR | 34 | – | 708 / – |
| 4 | EN | 74 | 105 | 1999 / 923 |
| 4 | TR | 48 | 94 | 2988 / 1599 |
| 8 | EN | 113 | 126 | 3550 / 1677 |
| 8 | TR | 97 | 108 | 4537 / 2340 |

- **Cold, vLLM leads at 4 and 8 requests in both languages.** At 4 requests Turkish's 2× longer prompts cost
  llama.cpp 35% of its throughput (48 vs 74 tok/s) and vLLM 10% (94 vs 105); at 8 requests both lose 14%.
- **Cold first tokens take 4–8× longer than the cached values above,** and Turkish waits 1.3–1.5× longer than
  English on llama.cpp, in line with vLLM (section 2c).
- vLLM was not measured at 1 request with the cache off. The same-day cache-on llama.cpp run reproduced the
  pattern above (TTFT 87–711 ms after the first repeat), but its Turkish throughput at 4 requests was 55 tok/s,
  not 76 as in the earlier run; that difference is not explained.

### 2c. Why Turkish waits longer: token count, not language

Upstream vLLM 0.18.1, Mistral-7B GPTQ, `gpu_memory_utilization` 0.20, closed-loop load, 5 repeats per cell after a
warm-up, 24 requests per run. **Prefix cache off** (`--no-enable-prefix-caching`), so every repeat pays the full
prefill; the queue is read from vLLM's `/metrics` every 0.25 s (`configs/gpu_6d_mnbt*.yaml`,
`python -m trbench.eval.queue_report --file results/gpu_6d_mnbt.jsonl`).
*Prompt tokens* = natural eval prompts, or both languages cut to exactly 300 tokens with the model's own tokenizer.

| Prompt tokens | Concurrency | EN TTFT p50 (ms) | TR TTFT p50 (ms) | TR / EN | Mean prompt tokens EN / TR |
|---|---|---|---|---|---|
| natural | 4 | 923 | 1599 | 1.73× | 200 / 399 |
| natural | 8 | 1677 | 2340 | 1.40× | 197 / 393 |
| 300 | 4 | 1360 | 1361 | 1.00× | 304 / 304 |
| 300 | 8 | 2341 | 2270 | 0.97× | 304 / 304 |

- **With equal prompt lengths the language difference disappears.** With natural prompts Turkish waits
  1.4–1.7× longer because its prompts have 2× the tokens (the tokenizer tax); cut to 300 tokens each, both
  languages wait the same. Five repeats per cell agree within ±4% at 4 requests.
- **It is not a request queue.** vLLM reported at most 2 waiting requests and no preemptions in any run.
- **It is not the per-step prompt budget.** Raising `--max-num-batched-tokens` from 2048 to 4096 did not shorten
  the Turkish wait at 8 requests (3059 ms, slower), and lowering it to 1024 did not lengthen the English one
  (1309 ms). An earlier version of this README suggested that budget as the cause; this run rules it out.
- **The prefix cache hides the cost.** With the cache on (vLLM's default) and the same prompts repeated, TTFT at
  4 requests drops to ~0.21 s in both languages after the first repeat (first repeat: 0.84 s EN, 1.40 s TR). Real
  traffic rarely repeats whole prompts, so the cold values above are the relevant ones; a shared system prompt
  would sit between the two.
- Polling `/metrics` does not change the result (EN, 4 requests: 920 ms off, 923 ms on).
- These numbers describe ~5–6 GB of vLLM memory on a V100 in eager mode; absolute values will differ elsewhere,
  but the proportionality to prompt tokens is what carries over.

### 2d. Context length on GPU (llama-bench)

Median of 3 repeats per cell; the GPU is shared, and single repeats occasionally dropped
(e.g. 37, 37, 21 tok/s), which the median ignores.

| Model | Decode tok/s, empty context | at 4,096 tokens of context | Change | Prefill tok/s (4,096-token prompt) |
|---|---|---|---|---|
| Aya-Expanse-8B | 33.1 | 30.9 | -7% | 702 |
| Llama-3.1-8B | 35.9 | 33.2 | -8% | 704 |
| Cosmos-TR-Llama-8B | 35.9 | 33.1 | -8% | 703 |
| Mistral-7B-v0.3 | 38.3 | 35.2 | -8% | 705 |
| Trendyol-7B | 37.8 | 34.8 | -8% | 706 |
| Qwen2.5-7B | 37.2 | 33.6 | -10% | 752 |
| Gemma-2-9B | 27.1 | 23.3 | -14% | 436 |

- Decoding with 4,096 tokens already in context is 7–10% slower (Gemma: 14%). Since Turkish needs
  1.1–2.2× more tokens for the same text, it reaches that point sooner.

### 2d+. Context window tax (matched token lengths, EN vs TR)

Turkish takes tax× more tokens for the same content, so we measured each model at the English
length E and at E × tax, the length the same content would have in Turkish (llama-bench, Q4_K_M,
GPU, median of 3). llama-bench fills the context with synthetic tokens, not real EN/TR text: these
rows show what the extra length costs, not a run on parallel documents. Gemma-2-9B
only at E = 1,024: longer Turkish contexts do not fit the 7.5 GB budget.
Data: `results/gpu_context.jsonl`, table: `python -m trbench.eval.context_tax`.

Content of 4,096 English tokens. KV cache values are estimated from each model's config
(fp16 K and V, layers × KV heads × head dim), not read from the GPU. The 8,192-token window is a
common reference size for comparison, not the models' limit: Llama-3.1 and Qwen2.5 support far
longer contexts, and the tax shrinks any window by the same factor.

| Model | Tax | TR tokens | KV cache EN / TR, est. fp16 (MB) | Content that fits an 8,192-token reference window (EN tokens) | Decode tok/s EN / TR | Change | Prefill EN / TR (s) |
|---|---|---|---|---|---|---|---|
| Trendyol-7B | 1.10 | 4,489 | 512 / 561 | 7,475 | 34.9 / 34.8 | -0% | 5.8 / 6.5 |
| Aya-Expanse-8B | 1.21 | 4,973 | 512 / 622 | 6,747 | 31.0 / 30.7 | -1% | 5.8 / 7.3 |
| Cosmos-TR-Llama-8B | 1.40 | 5,726 | 512 / 716 | 5,860 | 33.3 / 32.7 | -2% | 5.8 / 8.7 |
| Llama-3.1-8B | 1.40 | 5,726 | 512 / 716 | 5,860 | 33.3 / 32.7 | -2% | 5.8 / 8.7 |
| Qwen2.5-7B | 1.62 | 6,625 | 224 / 362 | 5,065 | 33.6 / 31.5 | -6% | 5.4 / 9.3 |
| Mistral-7B-v0.3 | 2.21 | 9,044 | 512 / 1,130 | 3,710 | 35.5 / 33.0 | -7% | 5.8 / 14.3 |

At 1,024 English tokens the pattern is the same and smaller (decode -0% to -3%; Gemma-2-9B:
26.4 / 25.9 tok/s, -2%, prefill 1.9 / 2.8 s).

- **The window is the biggest cost.** An 8,192-token reference window holds 3,710 English tokens' worth of
  Turkish content with Mistral-7B and 7,475 with Trendyol-7B. Long-document and RAG prompts hit
  the limit tax× sooner.
- **Prefill grows at least in proportion to the tax.** Mistral-7B reads the same content 2.5×
  slower in Turkish (14.3 vs 5.8 s), slightly more than its 2.21× token ratio, because attention
  cost grows with length. This is llama-bench prefill time for a single request, not a measured
  TTFT; in a server it is the main part of time to first token (served TTFT: sections 2c and 2e).
- **KV memory grows by the tax** (Mistral, estimated fp16: 1.1 GB instead of 0.5 GB per 4K-token request), which
  means fewer concurrent requests on the same GPU.
- **Per-token decode barely changes** (0–7%). The decode cost of Turkish is mostly in needing more
  tokens (section 2a), not in each token being slower.
- Cosmos-TR-Llama-8B and Llama-3.1-8B give identical numbers: same architecture, tokenizer and
  file size, so the same work.

### 2d++. Context tax on real parallel text, served TTFT

2d+ used synthetic tokens and single-request prefill time. Here the same content is real text: FLORES+
devtest sentences joined in order until the English side reaches ~1,024 or ~4,096 tokens (engine's own
tokenizer); the Turkish prompt is the **same sentence range**. Each prompt asks for a one-sentence summary;
we measure **served TTFT** on llama-server (Q4_K_M, one request at a time, prompt cache off, 8 different
documents per run, 16 output tokens, median of 3 repeats). Gemma-2-9B only at 1,024 (memory budget).
Data: `results/gpu_9_realtext.jsonl` (spans and token counts only; no FLORES+ text or model output is
stored), table: `python -m trbench.eval.phase9_report realtext`.

| Model | EN content | Prompt tokens EN / TR | Token ratio | TTFT EN / TR (ms) | TTFT ratio |
|---|---|---|---|---|---|
| Trendyol-7B | ~1K | 1,057 / 1,152 | 1.09 | 1,597 / 1,950 | 1.22 |
| Trendyol-7B | ~4K | 4,133 / 4,610 | 1.12 | 6,380 / 7,156 | 1.12 |
| Aya-Expanse-8B | ~1K | 1,050 / 1,226 | 1.17 | 1,586 / 1,960 | 1.24 |
| Aya-Expanse-8B | ~4K | 4,124 / 4,963 | 1.20 | 6,352 / 7,683 | 1.21 |
| Cosmos-TR-Llama-8B | ~1K | 1,052 / 1,413 | 1.34 | 2,017 / 2,152 | 1.07 ¹ |
| Cosmos-TR-Llama-8B | ~4K | 4,126 / 5,702 | 1.38 | 6,332 / 9,121 | 1.44 |
| Llama-3.1-8B | ~1K | 1,077 / 1,438 | 1.34 | 1,636 / 2,160 | 1.32 |
| Llama-3.1-8B | ~4K | 4,151 / 5,727 | 1.38 | 6,323 / 9,171 | 1.45 |
| Gemma-2-9B | ~1K | 1,060 / 1,434 | 1.35 | 2,548 / 3,443 | 1.35 |
| Qwen2.5-7B | ~1K | 1,084 / 1,664 | 1.54 | 1,509 / 2,441 | 1.62 |
| Qwen2.5-7B | ~4K | 4,144 / 6,620 | 1.60 | 5,829 / 9,766 | 1.68 |
| Mistral-7B-v0.3 | ~1K | 1,058 / 2,198 | 2.08 | 1,597 / 3,507 | 2.20 |
| Mistral-7B-v0.3 | ~4K | 4,131 / 9,036 | 2.19 | 6,434 / 15,836 | 2.46 |

¹ One of the three English repeats was disturbed (2,882 ms against 1,571 and 2,017 ms; the GPU is shared);
the Turkish repeats agree within 3%. With the fastest repeat per language the ratio is 1.35, in line with the
token ratio. No error in any run (0 / 624 requests).

- **The token ratio on real text matches the FLORES tokenizer tax** (section 1): Mistral 2.08–2.19 (tax
  2.21), Qwen 1.54–1.60 (1.62), Llama 1.34–1.38 (1.40), Trendyol 1.09–1.12 (1.10; see
  [CLAIMS](docs/CLAIMS.md), T8).
- **Served TTFT follows the token ratio, and at ~4K it grows faster.** Same content, Mistral-7B: 15.8 s in
  Turkish against 6.4 s in English (2.46×, token ratio 2.19). This confirms 2d+ with real text and served
  TTFT instead of synthetic tokens and llama-bench prefill.
- **Unexplained:** Trendyol-7B at ~1K has a TTFT ratio of 1.22 for a token ratio of 1.09, stable over all
  three repeats; at ~4K the two agree (1.12). We have no explanation and do not use the ~1K value.

### 2e. Earlier run on an exclusive GPU (historical)

Qwen2.5-7B-Instruct, vLLM, one V100 32 GB, 256 output tokens per request, median of 3 repeats.
*Provenance:* measured on 16 Nov 2026 with an earlier version of `configs/phase3.yaml`
(GPU memory utilization 0.80, CUDA graphs on). That setting used more memory than the shared
server's budget allows, so the config was retired; these numbers cannot be reproduced from the
current config and are kept as a historical result. Content tok/s = TR tok/s ÷ 1.62.

| Quant | Concurrency | EN tok/s | TR tok/s | TR content tok/s | TTFT p50 EN / TR (ms) |
|---|---|---|---|---|---|
| fp16 | 1 | 15.5 | 15.6 | 9.6 | 84 / 84 |
| fp16 | 4 | 61.0 | 60.6 | 37.4 | 217 / 196 |
| fp16 | 16 | 185.5 | 185.5 | 114.5 | 412 / 404 |
| fp16 | 32 | 273.8 | 265.0 | 163.6 | 540 / 602 |
| AWQ-int4 | 1 | 32.6 | 31.6 | 19.5 | 57 / 60 |
| AWQ-int4 | 4 | 124.6 | 122.7 | 75.7 | 117 / 125 |
| AWQ-int4 | 16 | 352.4 | 315.5 | 194.7 | 261 / 252 |
| AWQ-int4 | 32 | 449.9 | 431.0 | 266.0 | 529 / 554 |

- **The engine is language-neutral, the tokenizer is not.** Raw tok/s is almost identical
  for Turkish and English, yet Turkish users get ~38% less content per second.
- **AWQ-int4 roughly doubles throughput** over fp16 on V100 at every concurrency level
  (single-stream decoding is memory-bound, so 4× smaller weights pay off).
- Qwen2.5-14B AWQ-int4 (Turkish only, partial run): 17.7 tok/s at c=1, 203 tok/s at c=32.

Finding: GPTQ-int8 does not run on V100 (SM70) for models with attention bias
(e.g. Qwen), because the Marlin kernel does not support bias.

### 2f. Open-loop load: same content, same arrivals, half the capacity

Sections 2a–2e use closed-loop load (a new request starts when one finishes). Here requests arrive at a fixed
average rate (Poisson), whether or not the server keeps up, and **Turkish and English get the same arrival
times** (same seed per repeat). Upstream vLLM 0.18.1, Mistral-7B GPTQ, `gpu_memory_utilization` 0.20 (KV room
≈ 9,600 tokens), up to 8 running requests, prefix cache off, 256 output tokens per request.
Data: `results/gpu_9_openloop.jsonl`, table: `python -m trbench.eval.phase9_report openloop`.

**Real documents** (the ~1K FLORES+ documents of 2d++; prompt ≈ 1,055 EN / 2,300 TR tokens). Median of the
per-run medians; 32 requests × 3 repeats at 0.05–0.15 req/s, 48 × 5 at 0.2–0.4 (English at 0.4: 4 repeats;
the fifth was stopped when the rate sweep was cut short to measure the lower rates).

| Arrivals (req/s) | TTFT p50 EN / TR (s) | Preemptions per run EN / TR | Output tok/s EN / TR | Max waiting EN / TR |
|---|---|---|---|---|
| 0.05 | 1.4 / 4.6 | 0 / 0 | 12.5 / 12.2 | 0 / 3 |
| 0.10 | 1.4 / 87 | 0 / 1–49 | 24.4 / 17.2 | 0 / 16 |
| 0.15 | 1.5 / 137 | 0 / 37–52 | 34.6 / 17.7 | 2 / 20 |
| 0.20 | 1.8 / 301 | 0 / 94–109 | 46.3 / 15.2 | 10 / 36 |
| 0.40 | 30 / 397 | 0 / 103–108 | 58.0 / 14.8 | 22 / 42 |

- **Turkish saturates at less than half the load.** English keeps the median TTFT under 2 s up to 0.2 req/s
  (at 0.2 two of five repeats reach 3.1–3.6 s: the start of queueing) and saturates between 0.2 and 0.4. Turkish already queues at 0.1 req/s (TTFT 87 s in two of three repeats, 10 s in the
  third: 0.1 is at its edge) and never gets past ~15–18 output tok/s, against 58 tok/s for English.
- **The mechanism is KV memory.** A Turkish request holds ~2,550 tokens (prompt + output), an English one
  ~1,300, so about 3–4 Turkish requests fit in the KV room against 7. Above that vLLM preempts and recomputes
  Turkish requests (up to ~110 preemptions per run); English is never preempted. The same content costs
  Turkish its throughput, not only its TTFT.
- **Every pair agrees.** In all 18 paired runs (same rate, same repeat, same arrivals) Turkish p95 TTFT is
  higher than English.
- **The absolute knee depends on the KV room.** With 8 GB of a shared GPU the room is small; on a larger GPU both
  languages saturate later. The ratio comes from the token tax and should carry over; section 2g repeats it on
  2×T4.

**Short prompts** (eval prompts: 30 EN / 57 TR tokens, 48 requests × 3 repeats). The prompt difference is too
small to matter next to 256 output tokens: TTFT p50 0.21 / 0.25 s at 0.2 req/s, both saturate between 0.4 and
0.6, and at 0.6–0.8 the TR/EN ratio swings (0.48, 0.76) with the queue. Language costs capacity when the prompt
is long, not with chat-length prompts.

### 2g. Second hardware: Kaggle 2×T4

Does the TR/EN gap depend on the V100? The same code, eval set (`eval_sha` c1f5c457…) and FLORES+ documents
were run on a Kaggle notebook with two Tesla T4 GPUs (16 GB each, SM75, driver 580 / CUDA 13). Unlike the V100,
the GPUs were not shared, so the 8 GB budget does not apply: vLLM runs fp16 and AWQ models with tensor parallelism
over both GPUs (`gpu_memory_utilization` 0.90). llama.cpp is built from source (commit 7a7142b20) and uses one T4.
Absolute speeds are not comparable with the V100 tables; the ratios are.
Notebook: `scripts/kaggle_trbench.ipynb`, runner: `scripts/kaggle_run.sh`. Each row is the median of 3 repeats (open loop: 2);
0 errors in all 232 runs.

**Real parallel text, served TTFT** (setup of 2d++: llama-server Q4_K_M, one request at a time, cache off).
`results/kaggle_t4_realtext.jsonl`, `python -m trbench.eval.phase9_report realtext --file results/kaggle_t4_realtext.jsonl`.

| Model | EN content | Token ratio | TTFT ratio T4 | TTFT ratio V100 (2d++) |
|---|---|---|---|---|
| Llama-3.1-8B | ~1K | 1.34 | 1.34 | 1.32 |
| Llama-3.1-8B | ~4K | 1.38 | 1.42 | 1.45 |
| Qwen2.5-7B | ~1K | 1.54 | 1.51 | 1.62 |
| Qwen2.5-7B | ~4K | 1.60 | 1.66 | 1.68 |
| Mistral-7B-v0.3 | ~1K | 2.08 | 2.08 | 2.20 |
| Mistral-7B-v0.3 | ~4K | 2.19 | 2.33 | 2.46 |

The token counts are identical to the V100 run (same tokenizer, same text), and served TTFT again follows
them: Mistral-7B ~4K takes 10.4 s in Turkish against 4.5 s in English.

**Closed loop, short prompts, llama.cpp** (setup of 2a, cache off). Q4_K_M and Q8_0 give the same TTFT
ratios (within 0.04), so the gap does not depend on weight precision.
`results/kaggle_t4_llamacpp_cold.jsonl`, `results/kaggle_t4_llamacpp_q8.jsonl`, `phase9_report closed --file …`.

| Model (Q4_K_M) | TTFT ratio c = 1 / 4 / 8 | T4 tok/s EN / TR at c = 8 | V100 TTFT ratio c = 1 / 4 / 8 |
|---|---|---|---|
| Llama-3.1-8B | 1.26 / 1.25 / 1.20 | 83 / 82 | 1.16 / 1.12 / 1.17 |
| Qwen2.5-7B | 1.45 / 1.42 / 1.25 | 92 / 88 | 1.25 / 1.25 / 1.22 |
| Mistral-7B-v0.3 | 1.84 / 1.71 / 1.29 | 89 / 82 | 1.36 / 1.45 / 1.33 |

**Closed loop, vLLM 0.18.1, TP 2** (fp16 and a 14B model that do not fit the V100 budget; prefix cache off).
`results/kaggle_t4x2_vllm.jsonl`, `phase9_report closed --file results/kaggle_t4x2_vllm.jsonl`.

| Model | TTFT ratio c = 1 / 4 / 8 / 16 | tok/s EN / TR at c = 16 |
|---|---|---|
| Qwen2.5-7B fp16 | 1.41 / 1.26 / 1.28 / 1.48 | 351 / 331 |
| Mistral-7B-v0.3 fp16 | 1.66 / 1.78 / 1.32 / 1.90 | 346 / 305 |
| Qwen2.5-14B AWQ-int4 | 1.32 / 1.40 / 1.41 / 1.37 | 342 / 304 |

**Open loop, real ~1K documents** (setup of 2f, Mistral-7B **fp16** TP 2, 32 requests × 2 repeats, same arrival
times for both languages). `results/kaggle_t4x2_openloop.jsonl`, `phase9_report openloop --file …`.

| Arrivals (req/s) | TTFT p50 EN / TR (s) | Max waiting EN / TR | Output tok/s EN / TR | Preemptions |
|---|---|---|---|---|
| 0.2 | 0.5 / 1.1 | 0 / 2 | 37–58 / 37–56 | 0 |
| 0.4 | 0.5 / 1.6 | 2 / 6 | 70–100 / 68–93 | 0 |
| 0.8 | 4.7 / 13.9 | 11 / 16 | 130–133 / 102–104 | 0 |
| 1.2 | 10.4 / 20.1 | 16 / 20 | 139–142 / 105–106 | 0 |

- **The Turkish premium carries over.** Turkish TTFT is 1.2–1.9× English on both engines and both quantizations,
  and on real text it tracks the token ratio as on the V100. The ratios are somewhat larger on the T4 at low
  concurrency; with only one other GPU type we do not interpret that difference.
- **Decode speed is again language-neutral** up to 8 requests (≤ 8% apart, except the anomaly below). At 16 requests Turkish loses 6–12% on
  vLLM: longer prompts take more of each scheduling step.
- **Turkish still saturates first, through a different mechanism.** With 2×16 GB there is room for every request's
  KV cache (KV room ~101,000 tokens against ~9,600 in 2f; at most ~20% in use, no preemption), so the V100's preemption collapse does not occur. Turkish now queues
  on prefill compute instead: at 0.4 req/s its queue peaks at 6 requests against 2, and its output throughput levels off at
  ~105 tok/s against ~140 for English. The direction of 2f holds; the knee and the mechanism depend on the hardware.
- **One anomaly is hardware-independent:** llama.cpp Mistral-7B at 4 requests serves Turkish at 43 tok/s against
  67 for English (T4; V100: 48 against 74), while at 1 and 8 requests the two are close. Not investigated.
- **Caveat on outputs:** on vLLM, Qwen2.5-7B fp16 does not stop after its answer (it continues with
  `<tool_call>` and a new user turn) in both languages. Output length is fixed at 256 tokens, so timing is not
  affected, but these runs say nothing about answer quality.

## 3. Quantization tax on Turkish quality (llama.cpp, CPU)

550 items: parallel TR/EN reading (Belebele), knowledge (Global-MMLU,
culturally agnostic subset), math (GSM8K / GSM8K-TR), instruction following,
JSON extraction, plus a Turkish-only morphology set.

**Quantization tax = (accuracy loss in TR) − (accuracy loss in EN)** relative to fp16,
with bootstrap 95% confidence intervals.

Seven instruct models, GGUF built from the original weights (Qwen: official GGUF),
llama.cpp `b12470`, CPU, greedy decoding. fp16 accuracy (%, TR / EN), with the 8
mistranslated items removed (see below):

| Model | Reading | Knowledge | Math | Instruction | JSON | Morphology (TR) |
|---|---|---|---|---|---|---|
| Gemma-2-9B | 87 / 95 | 63 / 66 | 97 / 97 | 98 / 85 | 100 / 100 | 88 |
| Qwen2.5-7B | 85 / 95 | 45 / 68 | 79 / 95 | 78 / 75 | 100 / 100 | 64 |
| Aya-Expanse-8B | 84 / 96 | 53 / 63 | 69 / 85 | 70 / 83 | 100 / 100 | 90 |
| Cosmos-TR-Llama-8B | 75 / 96 | 50 / 55 | 69 / 77 | 67 / 77 | 100 / 100 | 88 |
| Llama-3.1-8B | 67 / 91 | 58 / 61 | 79 / 90 | 67 / 97 | 100 / 100 | 66 |
| Trendyol-7B v1.8 | 82 / 78 | 50 / 58 | 36 / 36 | 32 / 18 | 50 / 50 | 86 |
| Mistral-7B-v0.3 | 35 / 87 | 42 / 53 | 23 / 59 | 32 / 60 | 98 / 100 | 64 |

![Quantization tax](docs/quant_tax.png)

Quantization tax over 242 paired items (percentage points, positive = Turkish loses more,
95% bootstrap CI):

| Model | Q8_0 | Q4_K_M |
|---|---|---|
| Gemma-2-9B | +1.2 [−0.4, +3.3] | −0.0 [−2.5, +2.5] |
| Qwen2.5-7B | +1.2 [−1.7, +4.5] | +1.7 [−2.1, +5.4] |
| Aya-Expanse-8B | +2.1 [−0.8, +5.0] | +0.0 [−4.5, +5.0] |
| Cosmos-TR-Llama-8B | +0.8 [−2.5, +4.1] | −0.8 [−5.4, +3.7] |
| Llama-3.1-8B | −0.8 [−4.5, +2.9] | −1.7 [−7.4, +3.7] |
| Trendyol-7B v1.8 | −0.4 [−2.9, +2.1] | −2.9 [−7.4, +1.2] |
| Mistral-7B-v0.3 | −1.7 [−5.4, +1.7] | −2.5 [−7.4, +2.1] |

- **No measurable quantization tax in any of the seven models.** All 14 intervals include
  zero: down to Q4_K_M, Turkish does not degrade more than English.
- **The language gap is set by the base model, and it varies a lot.** Gemma-2-9B is at
  parity in math and close in knowledge; Qwen2.5-7B trails by 23 points in knowledge;
  Llama-3.1-8B trails by 24 in reading and by 30 in Turkish instruction following;
  Mistral-7B, the model with the worst tokenizer tax (2.21×), is weakest in Turkish overall.
- **Multilingual and Turkish-tuned models lead on morphology:** Aya 90, Gemma 88, Cosmos 88,
  Trendyol 86, against 64–66 for Qwen, Llama and Mistral.
- **Turkish fine-tuning helps Turkish, but can leak into structured output.** Trendyol-7B v1.8
  is the only model better in Turkish than in English at reading (82 vs 78), but half its
  JSON is invalid: it writes Turkish decimal commas (`"birim_fiyat": 3,75`) and Turkish keys
  even when the prompt is English. Cosmos (Llama-3 fine-tuned on Turkish) gains on reading
  and morphology over Llama-3.1-8B without that side effect.
- **Practical traps found along the way:**
  - Trendyol-7B v1.8 (Mistral-based) ships no chat template. llama.cpp silently fell back
    to ChatML and the first run was nonsense; the numbers above come from a re-run with its
    `[INST]` format (`configs/chat_templates/mistral_inst.jinja`). Check the template of
    every converted model; `scripts/queue_models.sh` now refuses to measure a model without one.
  - Aya printed its end-of-turn token (`<|END_OF_TURN_TOKEN|>`) as text, and answered
    multiple choice as a bare letter followed by an explanation. Responses were cut at the
    turn token (identical to a correct stop under greedy decoding; `trbench.eval.rescore`)
    and the scorer was fixed to read a bare letter followed by a newline. All models were
    re-scored with the same rules; only Aya and 4 Gemma items changed.

### Fourteen models on GPU (Q4_K_M)

Same 550 items, llama.cpp on the shared V100 (`scripts/gpu_quality.sh`), greedy decoding.
Seven newer models were added; the seven CPU models were rerun on GPU with the same GGUF files.
Paired items without the 8 translation errors; morphology is Turkish only. With 242 pairs a single
accuracy has a 95% interval of about ±5 points, so neighbours in the table are not distinguishable.

| Model | TR | EN | TR − EN | Morphology | Same result as CPU |
|---|---|---|---|---|---|
| Gemma-2-9B | 90% | 89% | +1 | 88% | 99% |
| Qwen3-8B | 81% | 92% | −11 | 92% | – |
| Qwen2.5-7B | 79% | 88% | −10 | 60% | 98% |
| Qwen3-4B | 77% | 91% | −14 | 70% | – |
| Gemma-3-4B | 76% | 87% | −11 | 88% | – |
| Aya-Expanse-8B | 76% | 86% | −10 | 92% | 97% |
| Llama-3.1-8B | 74% | 85% | −11 | 44% | 95% |
| Phi-4-mini | 70% | 88% | −19 | 64% | – |
| Cosmos-TR-Llama-8B | 70% | 82% | −12 | 84% | 96% |
| Trendyol-7B | 51% | 45% | +6 | 84% | 98% |
| Llama-3.2-3B | 50% | 76% | −26 | 42% | – |
| Granite-3.3-8B | 50% | 87% | −37 | 46% | – |
| Ministral-8B | 48% | 81% | −34 | 72% | – |
| Mistral-7B-v0.3 | 48% | 71% | −23 | 58% | 94% |

- **GPU and CPU agree.** For the seven models measured on both, 94–99% of items get the same
  right/wrong result and accuracy moves by at most 2 points: the quality numbers do not depend on the backend.
- **Three tiers in Turkish, one in English.** Paired tests on the same items (exact McNemar, Holm-corrected,
  `python -m trbench.eval.stats`) split the models into three Turkish tiers: Gemma-2-9B and Qwen3-8B on top
  (their 90% vs 81% is not a significant difference), seven models at 70–79%, and five at 48–51%. In English,
  nine models share the top tier.
- **Size is not the main factor for Turkish.** Gemma-3-4B and Qwen3-4B match or beat 8B models
  (Llama-3.1, Cosmos), while Granite-3.3-8B and Ministral-8B lose 34–37 points from English to Turkish.
- **English accuracy hides the gap.** Granite-3.3-8B is at 87% in English and 50% in Turkish;
  an English benchmark would rank it next to Gemma-3-4B.
- Two runs needed fixes, both documented in the code: Aya-Expanse printed its turn-end token as text
  (cut and rescored, as on CPU), and Qwen3-4B kept reasoning in plain text despite `--reasoning-budget 0`,
  so it was rerun with `enable_thinking=false` (`configs/gpu_quality_rerun.txt`).
  Raw rows: `results/gpu_quality.jsonl`; `python -m trbench.eval.gpu_quality_report` rebuilds the table.

### KV-cache quantization (GPU)

Same Q4_K_M weights, same 550 items, llama.cpp with flash attention; only the KV cache type changes
(`--cache-type-k/v` f16, q8_0, q4_0; `configs/gpu_kvcache.txt`, `configs/gpu_kvcache2.txt`). Memory is the
peak on the benchmark GPU during each run; tax is measured against the f16 cache on 242 paired items, 95% bootstrap CI.

| Model | KV cache | GPU memory (MiB) | TR loss | EN loss | KV tax [95% CI] |
|---|---|---|---|---|---|
| Gemma-2-9B | f16 | 12320 | – | – | – |
| | q8_0 | 11076 | +0.4 | +0.0 | +0.4 [−0.8, +2.1] |
| | q4_0 | 10404 | +0.0 | −1.7 | +1.7 [−0.8, +4.1] |
| Qwen3-8B | f16 | 9736 | – | – | – |
| | q8_0 | 9204 | −0.4 | +0.0 | −0.4 [−1.7, +0.8] |
| | q4_0 | 8916 | +0.4 | −0.8 | +1.2 [−2.9, +5.4] |
| Llama-3.1-8B | f16 | 9568 | – | – | – |
| | q8_0 | 9096 | +0.4 | +2.5 | −2.1 [−5.4, +0.8] |
| | q4_0 | 8840 | +5.4 | −0.4 | +5.8 [+0.4, +11.2] |
| Cosmos-TR-Llama-8B | f16 | 9568 | – | – | – |
| | q4_0 | 8840 | −1.7 | +1.2 | −2.9 [−7.4, +1.2] |
| Llama-3.2-3B | f16 | 6908 | – | – | – |
| | q4_0 | 6272 | +0.0 | −3.3 | +3.3 [−3.7, +10.7] |

- **q8_0 cache is free:** 0.5–1.2 GB less memory and no measurable change in either language.
- **q4_0 cache saves 0.6–1.9 GB and shows no consistent Turkish-specific loss.** Llama-3.1-8B was the one
  exception (Turkish −5.4 points, interval just above zero), so the run was repeated on two models of the same
  family. Neither shows it: Cosmos-TR-Llama-8B (same architecture, Turkish fine-tune) moves the other way, and
  Llama-3.2-3B loses nothing in Turkish. With eight comparisons, one interval excluding zero is what chance
  alone would produce about a third of the time; the Llama-3.1-8B result is best read as noise, not a family effect.
- Like weight quantization to Q4_K_M (section 3), a 4-bit KV cache did not cost Turkish more than English on any
  model in a way that held up. `python -m trbench.eval.kv_report` reproduces the table.

### How much of the gap is the benchmark's fault?

All 38 items that fp16 got wrong in Turkish but right in English were reviewed by hand:
**30 are genuine model errors, 8 are translation errors** that change the meaning of
the Turkish item, and 0 are scoring errors. Examples of meaning-changing errors:

- Belebele-TR: a "not true" option was negated in translation, so it became true;
  "rotation" became "orbit" in the passage but "rotation" in the options;
  "airline" became "airport" in the options.
- Global-MMLU-TR: "EXCEPT" was dropped, reversing the question; "H2O(s)" (solid)
  became "H2O(lar)" (a Turkish plural suffix).
- GSM8K-TR: "200 taps per minute with each foot" became ambiguous ("with both feet").

Turkish–English gap at fp16 after removing those 8 items:

| Category | Raw gap | Corrected gap |
|---|---|---|
| Reading | 16.7 pts | 9.0 pts |
| Knowledge | 27.5 pts | 23.7 pts |
| Math | 17.5 pts | 15.4 pts |

**About half of the reading gap comes from Belebele-TR translation quality, not from the
model.** The knowledge and math gaps are mostly real. Several other items contain term
errors that do not change the answer (e.g. "24 hours" → "24 seconds",
"discount rate" → "indirim oranı" instead of "reeskont oranı").

### Public vs original items

Belebele, Global-MMLU and GSM8K are public and may be in training data; the instruction and JSON items were
generated in this repository and are published nowhere else. TR−EN accuracy gap in points on the GPU run
(Q4_K_M), with 95% paired-bootstrap intervals (`python -m trbench.eval.breakdown`, which also gives per-category intervals):

| Model | Public: TR − EN | Original: TR − EN |
|---|---|---|
| Gemma-2-9B | −6 [−12, −1] | +9 [+4, +15] |
| Qwen3-8B | −14 [−22, −5] | −7 [−13, −3] |
| Qwen2.5-7B | −17 [−26, −10] | +0 [−5, +5] |
| Qwen3-4B | −13 [−20, −5] | −15 [−22, −9] |
| Aya-Expanse-8B | −11 [−20, −3] | −9 [−15, −3] |
| Llama-3.1-8B | −17 [−26, −8] | −4 [−13, +5] |
| Gemma-3-4B | −19 [−28, −10] | −1 [−3, +0] |
| Cosmos-TR-Llama-8B | −16 [−26, −6] | −7 [−14, −2] |
| Phi-4-mini | −20 [−29, −11] | −17 [−25, −10] |
| Trendyol-7B | +2 [−6, +10] | +10 [+5, +17] |
| Llama-3.2-3B | −17 [−26, −8] | −38 [−51, −25] |
| Ministral-8B | −31 [−42, −20] | −37 [−47, −27] |
| Granite-3.3-8B | −43 [−52, −34] | −30 [−39, −22] |
| Mistral-7B-v0.3 | −33 [−43, −23] | −11 [−18, −4] |

- **The Turkish gap is not only a benchmark artefact:** 9 of 14 models also trail in Turkish on items no model
  can have seen, by up to 38 points.
- **For most models the gap is larger on public benchmarks** (e.g. Qwen2.5-7B −17 vs 0, Gemma-3-4B −19 vs −1),
  consistent with the translation errors above; contamination may add to it, but these data cannot separate the two.
- Gemma-2-9B and Trendyol-7B do better in Turkish than English on the original items, driven by instruction following.

## 4. Quality vs. speed on CPU

`llama-bench` (llama.cpp `b12470`, 16 cores, 128 generated tokens, 3 repeats) on every GGUF,
with **Turkish content throughput = tok/s ÷ tokenizer tax** and Turkish accuracy over the
paired categories (mistranslated items removed).

![Quality vs speed](docs/pareto_cpu.png)

Q4_K_M, the fastest setting of each model:

| Model (Q4_K_M) | CPU tok/s | TR content tok/s | TR accuracy % |
|---|---|---|---|
| **Gemma-2-9B** | 8.7 | 6.2 | 89 |
| Qwen2.5-7B | 9.2 | 5.7 | 79 |
| **Aya-Expanse-8B** | 10.9 | 9.0 | 76 |
| Llama-3.1-8B | 11.7 | 8.4 | 74 |
| Cosmos-TR-Llama-8B | 11.9 | 8.5 | 72 |
| Trendyol-7B v1.8 | 12.5 | 11.3 | 50 |
| Mistral-7B-v0.3 | 13.0 | 5.9 | 46 |

- **Q4_K_M costs no measurable Turkish accuracy in any model** (point estimates within 1.2 points;
  losses larger than 5.4 points are excluded, `python -m trbench.eval.stats`) and is its fastest setting.
- **Gemma-2-9B Q4_K_M is the most accurate; Aya-Expanse-8B and Trendyol-7B Q4_K_M are the other points on the
  quality–speed frontier** (9.0 Turkish content tok/s at 76%, and the most Turkish content per second, 11.3, at 50%).
- Raw speed is not content speed: Mistral-7B is the fastest model in tokens (13.0 tok/s) but
  its 2.21× tax leaves it among the slowest in Turkish content (5.9).
- fp16 CPU speed depends on memory placement: Cosmos and Mistral fp16 measured 2.5 and
  2.7 tok/s, twice repeated, while their same-architecture twins (Llama, Trendyol) ran
  at 4.1–4.2 and all four match within 0.4 tok/s at Q8_0 and Q4_K_M. Compare models at
  Q8_0 or Q4_K_M.

### Input length

Q4_K_M, 16 cores. Prompt reading at 256 / 1,024 / 4,096 tokens, and generation with an
empty vs a 4,096-token context:

| Model | Read 256 | Read 1k | Read 4k (tok/s) | Generate, empty | Generate, 4k context |
|---|---|---|---|---|---|
| Qwen2.5-7B | 65.7 | 64.7 | 58.0 | 11.4 | 8.3 |
| Gemma-2-9B | 50.6 | 48.5 | 41.9 | 8.8 | 5.6 |
| Llama-3.1-8B | 62.3 | 60.2 | 52.6 | 11.9 | 8.3 |
| Trendyol-7B v1.8 | 62.1 | 59.7 | 53.6 | 12.9 | 7.9 |

Reading slows by 12–17% from 256 to 4,096 tokens; generation slows by 27–39% once 4,096
tokens sit in the context. Because the same Turkish text takes 1.2–2.2× the tokens, a
Turkish conversation reaches that slower regime sooner than an English one: the tokenizer
tax is paid again in long contexts.

## Summary

For a Turkish user of open 7–9B models: the engine serves Turkish as fast as English in
tokens, but the tokenizer decides how much Turkish content a GPU-hour delivers (44 to 100
content tok/s on the same GPU with the prompt cache off, a 2.3× cost difference per Turkish word) and, in our 8 GB-budget vLLM
runs with Mistral-7B, how long users wait for the first token (1.4–1.7× longer in Turkish with Mistral-7B on vLLM, cache off,
and equal once prompts have the same token count); quantization down to Q4_K_M costs Turkish no more than English in any of
seven models, and neither does a q8_0 or q4_0 KV cache; across fourteen models, Turkish accuracy ranges from 48% to 90% and does not follow
model size (4B Gemma-3 and Qwen3 beat several 8B models); and the remaining quality gap lies in the base model (small for Gemma-2-9B,
large for Llama-3.1-8B and Mistral-7B), partly inflated by translated benchmarks.

The same tax shrinks the context window: an 8,192-token reference window holds 3,710 to 7,475 English
tokens' worth of Turkish content, and prefill at the matched Turkish length takes up to 2.5× longer, while
per-token decode slows by only 0–7%.

On a second GPU type (Kaggle 2×T4, section 2g) the ratios hold: Turkish TTFT is 1.2–1.9× English on llama.cpp
and vLLM, Q4_K_M, Q8_0, fp16 and a 14B AWQ model, and it tracks the token ratio on real text.

Data-quality notes found while inspecting failures: translationese in Belebele-TR,
meaning errors in GSM8K-TR, term errors in Global-MMLU-TR.

## Limitations

**What was measured.** 4–9B open models; quality on 550 items (242 TR/EN pairs after removing 8 translation
errors, plus 50 Turkish-only morphology items), greedy decoding, one run per configuration, llama.cpp `b12470`.
Serving on one shared V100 (SM70) within ~8 GB: 4-bit models, at most 8 concurrent requests (Gemma-2-9B: 2),
closed-loop load (a new request starts when one finishes), fixed 256-token outputs. A second hardware run
(Kaggle 2×T4, not shared; section 2g) repeats the serving ratios with 3 models, Q8_0, fp16, a 14B AWQ model and up
to 16 requests.

**Observed (holds within that setup):**
- Tokenizer tax across 13 tokenizers, and that it sets Turkish content per second on the same engine and GPU.
- No measurable Turkish-specific loss from Q8_0 / Q4_K_M weights (7 models) or from a q8_0 / q4_0 KV cache
  (5 models). 242 pairs give intervals of roughly ±4–6 points: a smaller effect cannot be excluded.
- Turkish trails English on most models both on translated public benchmarks and on the original items
  written for this project (see *Public vs original items*), so the gap is not only contamination or translation.
- With vLLM's prefix cache off, Mistral-7B's Turkish time to first token is 1.4–1.7× the English one at 4–8
  concurrent requests, and the difference disappears when both prompts have the same number of tokens
  (section 2c). Neither a request queue, preemption nor the per-step prompt budget explains it. llama.cpp shows
  the same direction with the cache off: 1.3–1.5× at 1–8 requests (section 2b, *Cold cache*).

**Interpreted (likely, not proven here):**
- Part of the larger gap on public benchmarks comes from translation quality (8 confirmed errors) and possibly
  from contamination; this cannot be separated from item difficulty with the current data.

**Not generalizable from these data:**
- Absolute speeds, the engine ranking and the TTFT numbers beyond the two setups measured (V100 with ~8 GB,
  2×T4). The TR/EN ratios agree on both; two GPU types are still a small sample.
- TTFT and llama.cpp throughput in the first table of 2b and TTFT in 2e (prompt caches on, repeated prompts);
  2a, 2b *Cold cache* and 2c are measured cold, and 2d uses `llama-bench`, which has no prompt cache.
- Models above 14B and more than 16 concurrent requests (fp16, Q8_0 and one 14B AWQ model only on the T4s).
  Open-loop traffic is measured for one model (Mistral-7B) and two KV budgets (~9,600 tokens on the V100, ~101,000
  on the T4s); Turkish saturates first on both, but the saturation point and the mechanism (preemption vs
  prefill queueing) differ, so the absolute knee does not transfer.
- Tail latency. Each run has 16–32 requests, so p95/p99 are close to the maximum of a run; the README reports
  TTFT as p50 only. Three repeats suffice for throughput (spread ≤ 2.4% tok/s across repeats in 2a).
- Per-category differences: with 40–60 items per category the intervals are wide (up to ±18 points for knowledge).

Other limits: the engine comparison covers only Mistral-7B (the only 4-bit vLLM model that fit), with vLLM in
eager mode; upstream vLLM runs on the V100 only up to 0.18.x and without AWQ. GGUF files are built from the
original weights with llama.cpp `b12470` (Qwen and the newer models: published GGUF files).

Eval set: [HaticeB/tr-llm-bench-eval](https://huggingface.co/datasets/HaticeB/tr-llm-bench-eval)
(original items, IDs of third-party items, translation errata).

## Reproduce

Two installs, for two purposes:

- **Development** (run the tests, read the code, rerun the analysis on the published result files):
  `pip install -e ".[dev,tok]"`. `pyproject.toml` gives only lower bounds, so you get current versions.
- **Re-measuring** (numbers comparable to the ones above): install the pinned environment from `env/`,
  `pip install -r env/requirements-server.lock` for the benchmark venv and
  `env/requirements-vllm-upstream.lock` for upstream vLLM, and check the hardware and drivers against
  `env/SYSTEM.md`.

```bash
pip install -e ".[dev,tok]"
pytest -q
python -m trbench.tokenizer_tax.fertility
python -m trbench.eval.build
bash scripts/phase4_cpu.sh Qwen/Qwen2.5-7B-Instruct-GGUF qwen2.5-7b
python -m trbench.eval.analysis --model qwen2.5-7b
# GPU (on the server): bash scripts/gpu_bench.sh configs/gpu_llamacpp_cold.yaml, then
python -m trbench.eval.gpu_report
```

Every result row records where it came from: `git_commit` (and `git_dirty`), the SHA-256 of
the eval set and of the GGUF file, the engine build, and `fp`, a hash of every setting that
changes the result (max tokens, context, template, engine flags), and `exp`, an experiment ID built from
`fp`, the eval-set SHA, the weights SHA or model revision, the engine version and the git commit. A rerun
skips only rows with the same `exp`, and the reports use the latest experiment per model, so changing a
setting, the data or the code never silently reuses an old measurement.

The measurement environment is pinned in `env/`: `SYSTEM.md` (OS, CPU, RAM, GPU, driver, CUDA, llama.cpp
commit) and `pip freeze` lock files for the measurement venv and for upstream vLLM
(`bash scripts/env_snapshot.sh` regenerates them).
`python -m trbench.eval.audit_pairs` checks that each GSM8K TR/EN pair contains the same numbers:
36 of 40 match exactly; the other 4 were read by hand and are correct pairs written differently
(13:00 vs 1 PM, %25 vs 0.25, $1.00 vs 1, "ikişer" vs "2").

The benchmark ran on a shared server. `trbench.guard` watches the other GPUs and a
health endpoint (`TRBENCH_SERVICE_HEALTH`) and stops the run if it disturbs anything.
It checks every 30 s and stops after 2 consecutive violations, so it reacts within about
a minute; `scripts/gpu_bench.sh` also stops the benchmark if the guard process itself dies.

## License

Code: MIT (see `LICENSE`). Third-party benchmark items keep their own licenses and are not
redistributed; the dataset card lists them.
