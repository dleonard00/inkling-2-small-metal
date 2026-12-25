# inkling-2-small-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Thinking Machines Inkling-2-Small](https://huggingface.co/thinking-machines/Inkling-2-Small)** (594B-A17B), specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's untouched native mixed-precision weights (4-bit `NVFP4` layers 0–39, 8-bit `MXFP8` layers 40–47, full 16-bit `BF16` dense layers, output head, and conversation memory cache, plus the bundled `DSpark` speculative predictor) with **full native `1,048,576` (1M) token context** and **multi-image vision** — outperforming a stock server running a lossy 4-bit requantized checkpoint while keeping **100% native output quality**.

## Performance at a Glance

![Inkling-2-Small Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory), comparing the stock open-source `oMLX` server (running lossy 4.55-bit requantized [`Inkling-2-Small-oQ4e`](https://huggingface.co/mlx-community/Inkling-2-Small-oQ4e)) against `inkling-2-small-metal` running the full untouched native checkpoint:

| Benchmark | Stock `oMLX` (Lossy 4-Bit) | `inkling-2-small-metal` (100% Native, 1M + Vision) | Improvement |
| :--- | ---: | ---: | :--- |
| **Weight & Output Precision** | Lossy 4.55-bit (98.8% top-1 match) | **100% Untouched Native Precision** | **Zero quality loss** (100% bit-exact) |
| **Maximum Served Context** | 32K baseline *(1M requires multi-Mac `oMLX`)* | **1,048,576 tokens (Full Native 1M)** | **4/4 needle PASS up to 1,019,256 tokens** on 1 Mac |
| **Modalities** | Text + Image | **Text + Multi-Image Vision (`image_url`)** | **0 ms boot / 0 GB cold RSS** on text-only prompts |
| **Cold Start Time** | 113.7 s | **33.8 s** (34.3 s wall) | **3.3× faster startup** |
| **Single-User Speed (6-prompt median)** | 64.0 tokens/s (78.7 peak) | **81.5 tokens/s** (106.9 peak) | **+27% median / +36% peak** (`98.0%` med / `99.9%` peak vs 32K build, 6/6 bit-exact) |
| **Single-User Creative (temperature 0.6)** | Not measured on `oQ4e` *(native `oMLX`: 51–54)* | **82.8 tokens/s** (105.8 peak) | **1.5×–1.6×** vs native `oMLX` (`106.4%` vs 32K build) |
| **Code & File Editing (prompt-lookup)** | No prompt-lookup *(~64.0 `oQ4e` decode)* | **194.1 tokens/s** | **3.0× faster** than `oQ4e` decode, 100% bit-exact |
| **Concurrent Throughput (c4–c64)** | Capped (`--max-concurrent-requests 4`) | **64 live users** (`99.2%–101.6%` vs 32K build; up to **910.8 tok/s** peak) | Scales cleanly to **64 live users** (0 queue drops) |
| **4K / 16K Cold Prompt Reading** | 1,269 *(4K `oQ4e`)* / 1,121–1,340 *(8K–32K native)* | **2,226 / 2,254 tokens/s** (3/3 16K needle) | **+75% HTTP at 4K** / **~1.8× at 16K** (`100.2–100.3%` vs 32K build) |
| **4K / 16K Repeat Prompt Latency** | Not measured on `oQ4e` | **0.8 ms / 2.2 ms** exact (**213 / 238 ms** tail-edit) | **Up to 3,334× faster** than cold 16K |
| **Memory Footprint / Swap / GPU Errors** | 322.6 GB / 0 MB | **367.1 GiB cold RSS** (`403.8 → 429.1 GiB` peak `phys_footprint` @ 1.02M + vision) / **0.00 MB swap** | **0.77 GiB leaner cold `phys_footprint`** than 32K build; **0 GPU errors** |

> *Note on stock `oMLX` baseline:* The lossy 4.55-bit `Inkling-2-Small-oQ4e` checkpoint was removed after the initial baseline capture above. When re-tested on the untouched 366 GB native checkpoint under stock macOS memory settings (`iogpu.wired_limit_mb=0`), stock `oMLX 0.8.3` timed out during Metal weight evaluation (`kIOGPUCommandBufferCallbackErrorTimeout`); previously measured with raised wired limits at `51–54 tokens/s` solo decode and `1,121–1,340 tokens/s` solo 8K–32K prefill (`372 GB` RAM). `inkling-2-small-metal` loads the full native checkpoint in **33.8 s** on stock macOS settings with zero GPU errors.

### Full Native 1M Context Verification (Single M5 Ultra 512 GB)

Verified end-to-end with needle-in-a-haystack retrieval across the full context ladder while the vision sidecar remained warm in memory:

| Prompt Length | Prefill Speed | Decode Speed | SSE Keepalives | Global KV Pool Tier | Tree `phys_footprint` | Needle Result | Swap Delta |
| ---: | ---: | ---: | ---: | :--- | ---: | :---: | ---: |
| **65,246 tokens** | 1,919.6 tok/s | 35.5 tok/s | 3 | 262K tier (8 GiB) | 406.3 GiB | **PASS** | 0.00 MB |
| **251,456 tokens** | 1,177.2 tok/s | 23.6 tok/s | 21 | 262K tier (8 GiB) | 405.8 GiB | **PASS** | 0.00 MB |
| **513,918 tokens** | 735.1 tok/s | 14.3 tok/s | 69 | 524K tier (16 GiB) | 413.7 GiB | **PASS** | 0.00 MB |
| **1,019,256 tokens** | **407.0 tok/s** | **8.3 tok/s** | 250 | **1M tier (32 GiB)** | **429.1 GiB** | **PASS** | **0.00 MB** |

Over-context prompts (`> 1,048,576` tokens) return a clean HTTP `400` before touching GPU buffers.

## What This Engine Accomplishes

- **Full Native 1M Context on a Single Mac Studio:** Uses a lazy 3-tier global attention pool (`262K → 524K → 1M` positions, 8 → 16 → 32 GiB) that grows seamlessly on demand without restarting, staying `0.77 GiB` leaner cold than the earlier 32K build and peaking at **429.1 GiB `phys_footprint`** (`0.00 MB` swap) at **1,019,256 tokens**.
- **Zero-Overhead Multi-Image Vision (`image_url`):** Encodes Inkling-2 vision inputs through a lazy persistent MLX sidecar (`mm_sidecar/`) that never spawns on text-only prompts (**0 ms** startup penalty, **0 GiB** cold RSS overhead, and `97.4%` post-sidecar text decode retention). Verified on single real photos, **10/10 exact 10-image batches**, **7-photo multi-chunk prompts (7,678 tokens spanning 2 prefill chunks)**, prefix-cache isolation, and Anthropic `/v1/messages`.
- **Faster Than Lossy Quantization While Staying 100% Native:** Beats stock `oMLX`'s lossy 4.55-bit checkpoint by **+27%** in median decode speed, **+75%** in 4K HTTP prompt reading, and **3.3×** in cold startup time — while keeping the model's exact native `NVFP4` + `MXFP8` + `BF16` precision with zero logit divergence.
- **Complete API & Zero-Xcode Compatibility:** Provides OpenAI (`/v1/chat/completions`, `/v1/completions`, `tool_calls`, 4-level `reasoning_effort`: `none`/`low`/`medium`/`high`) and Anthropic (`/v1/messages`) streaming and non-streaming APIs with 10 s SSE keepalives during long prefills, and automatically compiles Apple Metal 4.1 shaders at startup if full Xcode is absent.

## Quality & Accuracy (`gBench`)

Evaluated live against the native HTTP server with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (`--eval-limit 10`):

- **Golden Set:** **PASS 14/14** — verified streaming & non-streaming OpenAI `tool_calls`, `role: "tool"` / chat-template handling, math, code, safety, and structured output.
- **Tier 2 Overall (8/8 Text Suites):** **`67.1%` raw** → **`68.4%` nuanced** (spirit-of-the-test formatting audit; `+11.3` pts raw over initial baseline).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `GSM8K` **90.0%**, `AMC/AIME` **80.0%**, `MedXpertQA` **70.0%**, `Multilingual MMLU` **70.0%**.

## How We Achieved These Improvements

- **Lazy 3-Tier 1M Global Memory & Shared-Scratch Sliding-Window Pool:** Global attention spans only 8 of the 48 layers (32 KiB/token), so separating global KV into a lazy 3-tier contiguous arena (`262K → 524K → 1M`) keeps cold memory flat (`403.8 GiB` `phys_footprint`) while scaling dynamically to 1M tokens. Permanent sliding-window rings stay compact by routing long prefills through a single shared 28 MB scratch buffer reused across all 40 local layers.
- **1M-Safe Rotary Precision, Adaptive Prefill Chunking & Split-KV Scaling:** Replaced float32 `pow`/phase math in the drafter's rotary embeddings with an exact compile-time 64-bit fixed-point turns table (keeping phase error at `2.1e-7` at 1M tokens), scaled prefill chunk sizes cleanly past 64K to avoid GPU command-buffer timeouts, and extended split-KV attention up to 32 splits with zero extra scratch memory.
- **Decoupled Lazy Vision Sidecar (`mm_sidecar/`):** Keeps the C++20 / Metal 4.1 decode hot path completely untouched. On the first image request, the server spawns the lightweight MLX vision encoder (~1.0–1.3 GiB), scatters projected visual embeddings directly after token embedding normalization (`ink_scatter_mm_embeds`), and bypasses text-only prefix KV caches automatically.
- **Regime-Split Apple M5 Matrix Kernels & Fast `DSpark` Drafting:** Pairs zero-spill small-batch `NVFP4`/`MXFP8` Mixture-of-Experts kernels for interactive decode with direct-gather 8-subgroup prefill super-kernels, bank-conflict-free 4-bit `DSpark` draft tiles, 3D ragged attention across 64 slots, escalating prompt-lookup decoding (**194.1 tokens/s** on verbatim file edits), and sub-millisecond exact-repeat snapshots.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces roofline profiling on Apple M5 Ultra, honest apples-to-apples comparisons against stock servers, strict A/B rejections of slower ideas, and full end-to-end HTTP accuracy gates.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges assumptions once incremental tuning hits a wall, producing structural wins like the lazy 3-tier 1M global memory layout, shared-scratch sliding-window pool, and decoupled lazy vision sidecar.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings (no system memory tweaks required).
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

The native checkpoint includes the bundled `DSpark` speculative drafter and vision encoder weights:

```bash
hf download thinking-machines/Inkling-2-Small \
  --local-dir "$HOME/models/thinking-machines/Inkling-2-Small"
```

### Build & Run

```bash
# 1. Build Metal 4.1 shaders, shared library, test tool, and native C++20 HTTP server
make -j4

# 2. Set up the isolated Python environment (prompt tokenizer helper)
uv sync

# 3. (Optional) Set up the isolated vision encoder sidecar for image_url / multi-image support
(cd mm_sidecar && uv sync)

# 4. Start the server on port 8116 (defaults to full 1,048,576 context)
MODEL_DIR="$HOME/models/thinking-machines/Inkling-2-Small" ./start.sh start

# Check status, restart, or stop cleanly
./start.sh status
./start.sh restart
./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API (text + reasoning)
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

Vision requests use standard OpenAI `image_url` or Anthropic `image` content blocks (including multi-image prompts with 10+ images) on the same `/v1/chat/completions` and `/v1/messages` endpoints.

## Credits & Acknowledgements

- **Thinking Machines** — for releasing [`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small) with native `NVFP4`/`MXFP8`/`BF16` weights, vision encoder, and bundled `DSpark` speculative drafter.
- **`@LazyLocalLLM` (`glm53-m5-ultra`)** — [GitHub](https://github.com/LazyLocalLLM/glm53-m5-ultra) for pioneering the 8-subgroup direct-gather Mixture-of-Experts prefill kernel pattern on Apple M5 Ultra, adapted here for interleaved `NVFP4` and `MXFP8` experts.
- **Iustin Tudor (`@iustintudor_`)** — [X post](https://x.com/iustintudor_/status/2133291577443234079) and [GitHub (`tudor-22`)](https://github.com/tudor-22) for Apple M5 Ultra MLX `oQ4e` speed benchmarks motivating our apples-to-apples native precision comparison.
- **VTX_Vortex (`@VTX_727`)** — [X post](https://x.com/VTX_727/status/2129959061118468563) for Metal 4 barrier-wave reduction analysis on Apple M5 Ultra inspiring our high-occupancy kernel fusions.
- **`oMLX` (`jundot/omlx`)** — [GitHub](https://github.com/jundot/omlx) and [`mlx-community/Inkling-2-Small-oQ4e`](https://huggingface.co/mlx-community/Inkling-2-Small-oQ4e) for the open-source Apple Silicon server baseline and `DSpark` reference.
- **Apoorv Saxena (`apoorvumang`)** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for lossless prompt n-gram drafting extended here with edit-boundary escalation.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for mathematically lossless speculative rejection sampling.
- **Agentic Optimization Playbooks:** [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
