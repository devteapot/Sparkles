# Sparkles v1.3.1 quality baseline report

This report records the unsteered quality baseline for Sparkles v1.3.1 running `models/qwen4_recipe_b_plus_h2.q4gb10` on NVIDIA DGX Spark GB10.
The checkpoint uses Recipe B+ H2 quantization with `21.7 GB` NVFP4 weights, FP8 per-layer embeddings, NVFP4 KV cache, BF16 GDN state, and DFlash2 speculative decoding.
All evaluations ran at git commit `6bb4fe2` with greedy decoding at `temperature = 0.0` and `top_p = 1.0` on the frozen seed-42 benchmark pack defined in `bench/eval_datasets/manifest.json`.

Tracked JSON files in this repository:

- `bench/baselines/bf16_reference.json` stores the exact BF16 PyTorch reference across `344` matched questions.
- `bench/baselines/v1_3_1_h2_unsteered.json` stores the locked `844`-question non-thinking H2 baseline with `reasoning_effort = off` and `max_tokens = 1024`.
- `bench/baselines/v1_3_1_h2_unsteered_thinking_low.json` stores the locked `364`-question thinking-low H2 baseline with `reasoning_effort = low` and `max_tokens = 2048`.
- `bench/eval_datasets/manifest.json` stores the SHA-256 hashes and item counts of the four benchmark files.

## Table 1. Exact paired BF16 reference versus Sparkles v1.3.1 Recipe B+ H2

Both systems answered the exact same `344` questions under non-thinking greedy decoding with `reasoning_effort = off` and `max_tokens = 1024`.
The BF16 reference loaded `models/Qwen4-35B-A3B` in PyTorch BF16 with sharded memory-mapped per-layer embeddings and `batch_size = 32`.
The subsets use deterministic stratification with seed `42`:

- HumanEval uses all `164` problems.
- GSM8K uses `60` problems across four length quartiles at `15` problems per quartile.
- MMLU-Pro uses `70` problems across all `14` subjects at `5` problems per subject.
- IFEval uses `50` prompts stratified by instruction count.

| Benchmark | Matched N | BF16 reference | Sparkles v1.3.1 H2 | Delta (percentage points) | Retention | Both pass | BF16 only | H2 only | Both fail | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HumanEval | 164 | 151/164 (92.07%) | 156/164 (95.12%) | +3.05 | 103.31% | 149 | 2 | 7 | 6 | 0.1797 |
| GSM8K | 60 | 59/60 (98.33%) | 57/60 (95.00%) | -3.33 | 96.61% | 57 | 2 | 0 | 1 | 0.5000 |
| MMLU-Pro | 70 | 53/70 (75.71%) | 54/70 (77.14%) | +1.43 | 101.89% | 48 | 5 | 6 | 11 | 1.0000 |
| IFEval prompt strict | 50 | 35/50 (70.00%) | 37/50 (74.00%) | +4.00 | 105.71% | 32 | 3 | 5 | 10 | 0.7266 |
| Pooled | 344 | 298/344 (86.63%) | 304/344 (88.37%) | +1.74 | 102.01% | 286 | 12 | 18 | 28 | 0.3616 |

No benchmark shows a statistically significant difference between exact BF16 and `21.7 GB` NVFP4 H2.
Every two-sided exact McNemar p-value sits at or above `0.1797`, and the pooled p-value across `344` pairs is `0.3616`.
Sparkles H2 passes `304/344` questions at `88.37%` compared to `298/344` at `86.63%` for BF16, with `18` H2-only passes and `12` BF16-only passes.
The BF16 reference ran at `15.27` aggregate tokens per second across `88,575` completion tokens in `5,798.77` seconds.

### Paired IFEval detail on the 50 matched prompts

The `50` matched IFEval prompts contain `76` verifiable instructions.

| Metric | BF16 reference | Sparkles v1.3.1 H2 | Delta (percentage points) | Both pass | BF16 only | H2 only | Both fail | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prompt strict | 35/50 (70.00%) | 37/50 (74.00%) | +4.00 | 32 | 3 | 5 | 10 | 0.7266 |
| Prompt loose | 40/50 (80.00%) | 42/50 (84.00%) | +4.00 | 37 | 3 | 5 | 5 | 0.7266 |
| Instruction strict | 60/76 (78.95%) | 62/76 (81.58%) | +2.63 | None | None | None | None | None |
| Instruction loose | 65/76 (85.53%) | 67/76 (88.16%) | +2.63 | None | None | None | None | None |

## Table 2. Locked full unsteered H2 baseline

Future `.svec` steering evaluations compare against the full `844`-question non-thinking baseline and the `364`-question thinking-low baseline.
Both runs executed against `build/sparkles_server` with `concurrency = 8`, zero errors, zero lazy CUDA graph captures, and unsteered defaults.

| Suite and mode | Questions | Passed | Accuracy | Mean completion tokens | Median / p95 latency | Notes |
|---|---:|---:|---:|---:|---:|---|
| HumanEval non-thinking | 164 | 156 | 95.12% | 220.79 | 7.779 s / 19.769 s | 6 assertion errors, 2 runtime errors |
| GSM8K non-thinking | 200 | 191 | 95.50% | 297.87 | 10.518 s / 18.841 s | 9 wrong numeric values |
| MMLU-Pro non-thinking | 280 | 214 | 76.43% | 285.14 | 9.728 s / 31.980 s | 20 per subject across 14 subjects |
| IFEval non-thinking prompt strict | 200 | 151 | 75.50% | 394.26 | 9.451 s / 26.544 s | Prompt loose 81.50%, 307.3 tokens per second |
| Non-thinking pooled | 844 | 712 | 84.36% | 301.51 | None | Macro accuracy 85.64%, 254,472 tokens |
| GSM8K thinking-low | 200 | 193 | 96.50% | 208.48 | 4.855 s / 10.340 s | 7 wrong values, 325.8 tokens per second |
| HumanEval thinking-low | 164 | 156 | 95.12% | 332.19 | 6.793 s / 21.763 s | 7 assertion errors, 1 empty, 300.8 tokens per second |
| Thinking-low pooled | 364 | 349 | 95.88% | 264.22 | None | Macro accuracy 95.81%, 311.13 aggregate tokens per second |

### Thinking-low versus non-thinking comparison on 364 shared questions

| Benchmark | Matched N | Non-thinking | Thinking-low | Delta (percentage points) | Both pass | Non-thinking only | Thinking-low only | Both fail | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 200 | 191/200 (95.50%) | 193/200 (96.50%) | +1.00 | 189 | 2 | 4 | 5 | 0.6875 |
| HumanEval | 164 | 156/164 (95.12%) | 156/164 (95.12%) | 0.00 | 150 | 6 | 6 | 2 | 1.0000 |
| Pooled | 364 | 347/364 (95.33%) | 349/364 (95.88%) | +0.55 | 339 | 8 | 10 | 7 | 0.8145 |

### 112-position BF16 logit fidelity

Teacher-forced logit fidelity on the `112`-position `bench/ref_logits` set measures numerical agreement against exact BF16 weights:

| Metric | Recipe B+ H2 |
|---|---:|
| Prefill mode 1 W4A4 mean KL | 0.1367 |
| Prefill mode 2 W4A16 full stack mean KL | 0.0966 |
| Top-1 token agreement in mode 2 | 95.54% |
| Top-5 token agreement in mode 2 | 100.00% |
| Confident disagreements in mode 2 | 4/98 |

### MMLU-Pro 14-subject breakdown on the full 280-question H2 baseline

Each subject contains `20` stratified questions from `TIGER-Lab/MMLU-Pro`.

| Subject | Passed | Total | Accuracy |
|---|---:|---:|---:|
| biology | 19 | 20 | 95.00% |
| business | 11 | 20 | 55.00% |
| chemistry | 15 | 20 | 75.00% |
| computer science | 19 | 20 | 95.00% |
| economics | 16 | 20 | 80.00% |
| engineering | 16 | 20 | 80.00% |
| health | 17 | 20 | 85.00% |
| history | 11 | 20 | 55.00% |
| law | 11 | 20 | 55.00% |
| math | 20 | 20 | 100.00% |
| other | 15 | 20 | 75.00% |
| philosophy | 16 | 20 | 80.00% |
| physics | 17 | 20 | 85.00% |
| psychology | 11 | 20 | 55.00% |
| Total | 214 | 280 | 76.43% |

### IFEval strict and loose scores on the full 200-prompt H2 baseline

The `200` stratified prompts from `google/IFEval` contain `308` programmatic instruction checks.

| Metric | Passed | Total | Accuracy |
|---|---:|---:|---:|
| Prompt strict | 151 | 200 | 75.50% |
| Prompt loose | 163 | 200 | 81.50% |
| Instruction strict | 256 | 308 | 83.12% |
| Instruction loose | 268 | 308 | 87.01% |

## Evaluating a steering candidate against the locked baseline

Start `build/sparkles_server` with the `.svec` file preloaded through `--steering-vec`:

```bash
flock /tmp/qwen4_gpu.lock ./build/sparkles_server \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --steering-vec runs/my_behavior/champion.svec \
  --host 127.0.0.1 \
  --port 8000
```

Run the full `844`-question suite against the live server with `--steering-json`:

```bash
.venv-ref/bin/python tools/eval_suite.py \
  --server-url http://127.0.0.1:8000 \
  --concurrency 8 \
  --enable-thinking false \
  --max-tokens 1024 \
  --temperature 0.0 \
  --benchmarks humaneval,gsm8k,mmlu_pro,ifeval \
  --steering-json '{"vector":"champion","proj_scale":-0.5,"add_scale":0.0,"decode_only":true,"tool_safe":true}' \
  --label "Sparkles v1.3.1 H2 + champion.svec" \
  --out-summary bench/baselines/candidate_svec.json \
  --out-jsonl bench/baselines/candidate_svec.jsonl
```

Compare the steered candidate against the locked unsteered baseline with exact McNemar flips:

```bash
.venv-ref/bin/python tools/eval_suite.py \
  --compare-baseline bench/baselines/v1_3_1_h2_unsteered.json \
  --candidate bench/baselines/candidate_svec.json
```

To run a fast stratified screen before the full `844`-question pass, add `--stratified-counts humaneval:164,gsm8k:60,mmlu_pro:70,ifeval:50` to the evaluation command.
The `--compare-baseline` command intersects on exact matching question IDs, so partial stratified runs still produce exact paired McNemar statistics.

Run the zero-GPU self-test suite after any edit to `tools/eval_suite.py`:

```bash
.venv-ref/bin/python tools/eval_suite.py --self-test
```
