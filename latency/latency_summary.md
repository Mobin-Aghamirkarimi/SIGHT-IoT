# Local CPU Inference Latency Benchmark Summary

- **Timestamp (UTC):** 2026-11-25T22:13:58Z
- **Execution device:** CPU-only (num_gpu=0)
- **Ollama version:** 0.40.18
- **CPU:** 11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz
- **Cores / threads:** 4 physical / 8 logical
- **System RAM:** 15.7 GiB
- **OS / Python:** Windows 11 (AMD64) / Python 3.12.0
- **Protocol:** 2 warm-up prompts (excluded) + 40 timed C1 prompts per model; `temperature=0`, `top_k=1`, `num_predict=48`, `num_ctx=4096`, `seed=20261117`, JSON schema constrained decoding; reporting slot = 300 s.

| Model tag | Quantization | Params | Model RAM (GiB) | Median latency (s) | p95 latency (s) | Median / 300 s (%) | p95 / 300 s (%) | Valid JSON |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `llama3.2` | Q4_K_M | 3.2B | 2.39 | 5.838 | 15.122 | 1.95% | 5.04% | 40/40 |
| `gemma2:2b` | Q4_0 | 2.6B | 1.80 | 6.659 | 6.945 | 2.22% | 2.31% | 40/40 |
| `granite3.1-dense:2b` | Q4_K_M | 2.5B | 1.84 | 6.161 | 6.352 | 2.05% | 2.12% | 40/40 |
| `qwen2.5:3b` | Q4_K_M | 3.1B | 2.02 | 7.005 | 7.360 | 2.34% | 2.45% | 40/40 |
