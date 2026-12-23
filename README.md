# inkling2-small-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Thinking Machines Inkling-2-Small](https://huggingface.co/thinking-machines/Inkling-2-Small)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's untouched native mixed-precision weights (4-bit `NVFP4` layers 0–39, 8-bit `MXFP8` layers 40–47, full 16-bit `BF16` dense layers, output head, and conversation memory cache, plus the bundled `DSpark` speculative predictor) — outperforming a stock server running a lossy 4-bit requantized checkpoint while keeping **100% native output quality**.

## Performance at a Glance

![Inkling-2-Small Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory), comparing the stock open-source `oMLX` server (running lossy 4.55-bit requantized [`Inkling-2-Small-oQ4e`](https://huggingface.co/mlx-community/Inkling-2-Small-oQ4e)) against `inkling2-small-metal` running the full untouched native checkpoint:

| Benchmark | Stock `oMLX` (Lossy 4-Bit) | `inkling2-small-metal` (100% Native) | Improvement |
| :--- | ---: | ---: | :--- |
| **Weight & Output Precision** | Lossy 4.55-bit (98.8% top-1 match) | **100% Untouched Native Precision** | **Zero quality loss** (100% bit-exact) |
| **Cold Start Time** | 113.7 s | **34.3 s** | **3.31× faster startup** |
| **Single-User Speed (6-prompt median)** | 64.0 tokens/s (78.7 peak) | **82.0 tokens/s** (106.4 peak, 95.2 direct) | **+28% median / +35% peak** |
| **Single-User Creative (temperature 0.6)** | Not measured on `oQ4e` *(native `oMLX`: 51–54)* | **82.8 tokens/s** (105.5 peak) | **1.5×–1.6×** vs native `oMLX`, exact lossless sampling |
| **Thinking Mode** | 63.3 tokens/s | **69.9 tokens/s** | **+10% faster**, full reasoning blocks |
| **Code & File Editing (prompt-lookup)** | No prompt-lookup *(~64.0 `oQ4e` decode)* | **194.1 tokens/s** | **3.0× faster** than `oQ4e` decode, 100% bit-exact |
| **32 / 64 Simultaneous Users (combined)** | Capped (`--max-concurrent-requests 4`, queue 32) | **654.6 / 910.8 tokens/s** (489.6 / 759.3 end-to-end) | Scales cleanly to **64 live users** (0 queue drops) |
| **4K / 16K Cold Prompt Reading** | 1,269 *(4K `oQ4e`)* / 1,121–1,340 *(8K–32K native)* | **2,065 / 2,201 tokens/s** (2,427 / 2,369 direct) | **+63% HTTP at 4K** / **~1.8× at 16K** (3/3 needle) |
| **4K / 16K Repeat Prompt Latency** | Not measured on `oQ4e` *(native `oMLX` load timeout)* | **1.4 ms / 2.2 ms** exact (**213 / 238 ms** tail-edit) | **Up to 3,334× faster** than cold 16K |
| **Peak Memory / Swap / GPU Errors** | 322.6 GB / 0 MB | **367.4 GB (64 slots) / 0 MB swap / 0 errors** | **16.3 GB smaller** cache pool than 32-slot build |

> *Note on stock `oMLX` baseline:* The lossy 4.55-bit `Inkling-2-Small-oQ4e` checkpoint was removed after the initial baseline capture above. When re-tested on the untouched 366 GB native checkpoint under stock macOS memory settings (`iogpu.wired_limit_mb=0`), stock `oMLX 0.8.3` timed out during Metal weight evaluation (`kIOGPUCommandBufferCallbackErrorTimeout`); previously measured with raised wired limits at `51–54 tokens/s` solo decode and `1,121–1,340 tokens/s` solo 8K–32K prefill (`372 GB` RAM). `inkling2-small-metal` loads the full native checkpoint in **34.3 s** on stock macOS settings with zero GPU errors.

## What This Engine Accomplishes

- **Faster Than Lossy Quantization While Staying 100% Native:** Beats the stock `oMLX` server's lossy 4.55-bit checkpoint by **+28%** in median decode speed, **+63%** in HTTP prompt reading, and **3.3×** in cold startup time — while keeping the model's exact native `NVFP4` + `MXFP8` + `BF16` precision with zero logit divergence.
- **64 Simultaneous Users with Smaller Memory Footprint:** Combines an elastic 64-slot global attention pool with a shared-scratch sliding-window attention pool, cutting conversation cache memory by **16.3 GB** compared to an earlier 32-slot design while doubling user capacity to **910.8 tokens/s** combined throughput.
- **Sub-3 ms Exact Repeated Prompts:** Restores exact post-prefill state in a fraction of a millisecond with zero extra GPU memory, dropping 4K and 16K repeat prompt latency to **1.4 ms** and **2.2 ms**.
- **Complete API & Zero-Xcode Compatibility:** Provides OpenAI (`/v1/chat/completions`, `/v1/completions`, `tool_calls`) and Anthropic (`/v1/messages`) streaming and non-streaming APIs, and automatically compiles Apple Metal 4.1 shaders at startup if full Xcode is absent.

## Quality & Accuracy (`gBench`)

Evaluated live against the native HTTP server with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (`--eval-limit 10`, text-only model):

- **Golden Set:** **PASS 14/14** — verified streaming & non-streaming OpenAI `tool_calls`, `role: "tool"` / chat-template handling, math, code, safety, and structured output.
- **Tier 2 Overall (8/8 Text Suites):** **`67.1%` raw** → **`68.4%` nuanced** (spirit-of-the-test formatting audit; `+11.3` pts raw over Dec 17 baseline).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `GSM8K` **90.0%**, `AMC/AIME` **80.0%**, `MedXpertQA` **70.0%**, `Multilingual MMLU` **70.0%**.

## How We Achieved These Improvements

- **Shared-Scratch Sliding-Window Pool & Elastic 64-Slot Global Memory:** Shrunk permanent per-user sliding-window rings and routed long solo prefills through a single shared 28 MB scratch buffer reused across all 40 local layers — saving **58 GB** of wired GPU memory compared to naive 64-slot allocation. Global attention layers share one contiguous 8 GB pool that dynamically assigns 4K, 8K, 16K, or 32K spans with zero page-table overhead.
- **Regime-Split Apple M5 Matrix Kernels for Mixed `NVFP4`/`MXFP8` Experts:** Built specialized Apple Metal 4.1 Mixture-of-Experts kernels for each batch regime: zero-spill small-batch kernels for interactive decode, compact 3-workgroup-per-core matrix waves for medium batches (8–32 users), and direct-gather 8-subgroup super-kernels for long-prompt reading (eliminating a 14.5 GB intermediate gather pass and lifting 4K prefill by over 22%).
- **Adaptive Multi-User Speculation Crossover & Fast `DSpark` Drafting:** Accelerated the bundled `DSpark` drafter by **38%** at 32 users via bank-conflict-free 4-bit matrix tiles and collapsed 3,072 per-user attention dispatches into 48 single 3D ragged dispatches. Above 32 simultaneous users, where Mixture-of-Experts routing saturates all experts anyway, the engine automatically switches to pure batched decoding — unlocking **910.8 tokens/s** at 64 users.
- **Escalating Prompt-Lookup Decoding & Turn-Boundary Caching:** Matches repeated prompt spans up to 127 tokens per verification step with exact convolution-state rollback on edit boundaries (**194.1 tokens/s** on verbatim file edits), paired with an exact turn-boundary tokenizer cache and zero-cost exact-repeat snapshots (**2.2 ms** at 16K).
- **Parallel Weight Loading & Native C++20 Serving:** Overlaps 4-thread GPU shader compilation and 8-thread weight preparation directly behind 366 GB of SSD reads (**34.3 s** cold start vs **113.7 s** on stock `oMLX`) and serves tokens directly from a native C++20 HTTP server with no Python on the decode hot path.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces roofline profiling on Apple M5 Ultra, honest apples-to-apples comparisons against stock servers, strict A/B rejections of slower ideas, and full end-to-end HTTP accuracy gates.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges assumptions once incremental tuning hits a wall, producing structural wins like the shared-scratch sliding-window pool, elastic contiguous global memory layout, and the 33-user Mixture-of-Experts speculation crossover.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

The native checkpoint includes the bundled `DSpark` speculative drafter:

```bash
hf download thinking-machines/Inkling-2-Small \
  --local-dir "$HOME/apps/ai/models/thinking-machines/Inkling-2-Small"
```

### Build & Run

```bash
# 1. Build Metal 4.1 shaders, shared library, test tool, and native C++20 HTTP server
make -j4

# 2. Set up the isolated Python environment (prompt tokenizer helper)
uv sync

# 3. Start the server on port 8116
MODEL_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Small" ./start.sh start

# Check status, restart, or stop cleanly
./start.sh status
./start.sh restart
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API
curl -s http://127.0.0.1:8116/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "messages": [{"role": "user", "content": "Write a Python merge_intervals function with type hints."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "reasoning_effort": "high"
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:8116/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Thinking Machines** — for releasing [`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small) with native `NVFP4`/`MXFP8`/`BF16` weights and the bundled `DSpark` speculative drafter.
- **`@LazyLocalLLM` (`glm53-m5-ultra`)** — [GitHub](https://github.com/LazyLocalLLM/glm53-m5-ultra) for pioneering the 8-subgroup direct-gather Mixture-of-Experts prefill kernel pattern on Apple M5 Ultra, adapted here for interleaved `NVFP4` and `MXFP8` experts.
- **Iustin Tudor (`@iustintudor_`)** — [X post](https://x.com/iustintudor_/status/2133291577443234079) and [GitHub (`tudor-22`)](https://github.com/tudor-22) for Apple M5 Ultra MLX `oQ4e` speed benchmarks motivating our apples-to-apples native precision comparison.
- **VTX_Vortex (`@VTX_727`)** — [X post](https://x.com/VTX_727/status/2129959061118468563) for Metal 4 barrier-wave reduction analysis on Apple M5 Ultra inspiring our high-occupancy kernel fusions.
- **`oMLX` (`jundot/omlx`)** — [GitHub](https://github.com/jundot/omlx) and [`mlx-community/Inkling-2-Small-oQ4e`](https://huggingface.co/mlx-community/Inkling-2-Small-oQ4e) for the open-source Apple Silicon server baseline and `DSpark` reference.
- **Apoorv Saxena (`apoorvumang`)** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for lossless prompt n-gram drafting extended here with edit-boundary escalation.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for mathematically lossless speculative rejection sampling.
- **Agentic Optimization Playbooks:** [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
