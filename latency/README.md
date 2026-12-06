# Local CPU Latency Benchmark for Small LLM Controllers

Standalone benchmark to measure per-reading inference latency of the four small
open-weight models (`llama3.2`, `gemma2:2b`, `granite3.1-dense:2b`,
`qwen2.5:3b`) on a local CPU via Ollama, using the exact plain-prompt (`C1`)
inputs, JSON output schema, and deterministic decoding parameters of the
greenhouse control study.

## Protocol

- **Models:** `llama3.2`, `gemma2:2b`, `granite3.1-dense:2b`, `qwen2.5:3b`
- **Prompts (`prompts_c1_40.jsonl`):** 2 warm-up prompts (excluded from timing)
  followed by 40 real `C1` study prompts selected with fixed seed `20261117`
  (`bench40` subsample, 23 fresh / 6 valid-held / 11 stale-held).
- **Execution mode:** Locked to CPU-only (`num_gpu: 0`) by default. Pass
  `--allow-gpu` only if intentionally benchmarking GPU-accelerated execution;
  the selected mode is recorded in the output files.
- **Decoding options:** `temperature=0`, `top_k=1`, `top_p=1.0`, `min_p=0.0`,
  `repeat_penalty=1.0`, `repeat_last_n=0`, `num_predict=48`, `num_ctx=4096`,
  `seed=20261117`, constrained JSON schema (`Fan`, `Watering`, `WaterPump` in
  `ON | OFF | ABSTAIN`).
- **Reported outputs (`latency_results.json`, `latency_summary.md`):** CPU
  model, physical cores and logical threads, total system RAM, loaded model RAM
  footprint (`/api/ps`), model tag and quantization (`/api/show`), Ollama
  version, median and 95th-percentile latency per model, valid JSON rate, and
  latency as a percentage of the 300-second reporting slot.

## Prerequisites

1. Python 3.9 or later (uses only the Python standard library; no third-party
   packages required).
2. [Ollama](https://ollama.com/) installed and running locally at
   `http://127.0.0.1:11434`.
3. For repeatable CPU measurements on a laptop: connect AC power and close
   heavy background applications. Downloading the four quantized models requires
   approximately 7 GB of disk space once; running all four models on a modern
   4-core laptop CPU typically takes 30-60 minutes.

## Usage

Step 1: Pull the four models once:

```bash
python bench_latency.py pull
```

Step 2: Run the CPU benchmark:

```bash
python bench_latency.py run
```

Outputs are written to `latency_results.json` and `latency_summary.md` in the
same directory (override with `--out-dir`).

To validate the prompt file, schema, decoding options, and hardware detection
without contacting Ollama:

```bash
python bench_latency.py run --dry-run
```
