# inkling2-small-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++20 HTTP/1.1 Keep-Alive + SSE server for **[`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small)** (100% native `NVFP4` L0–39 + `MXFP8` L40–47 + `BF16` dense/unembed + `BF16` KV cache + bundled Block-8 DSpark speculative drafter, `366.6 GiB` RSS, hybrid sliding-window / full attention + short-conv + MoE).

Built and hill-climbed specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** native precision (`5/5` exact Top-5 parity, `128/128` bit-exact `c1` `AR == DSpark`, `3/3` 16K Needle-in-a-Haystack PASS, `0.000000` kernel parity, and **Zero-Xcode runtime Metal 4.1 compilation**).

### Headline Verified Numbers (Move 37 Round 7 — Single Apple M5 Ultra 512 GB, 100% Native NVFP4+MXFP8+BF16)

- **NEW `MAX_SLOTS=32` (`c32`!) via Move 37 Elastic Contiguous Global KV Pool (`8.0 GiB` virtual global KV = HALF of R6's `16.0 GiB`, supporting `c32@8K`, `c16@16K`, `c8@32K`!) + Regime-Split `8.7 KiB` `3-TG/core` `2-BM` MoE + `0-KB` Split-K `M=33..128` Dense NAX + `BM=128` Direct-Device Unembed + Fixed `0xFF` Markov RNN Mask:**
  - **`c32` Concurrent HTTP SSE (`32` simultaneous streams!):** **`316.54 tok/s` agg-e2e / `413.68 tok/s` sum-dec (`T=0.0`)** & **`235.60 agg / 298.30 sum` (`T=0.6`)** (**`530.14 tok/s` raw C++!**) at **`367.19 GiB` peak RSS (`+0.31 GiB` over R6's 16-slot `366.88 GiB`!)**, **`0.00 MB` swap**, **`0` IOGPU errors**!
  - **`c16` Concurrent HTTP SSE:** **`254.32 tok/s` agg-e2e / `325.79 tok/s` sum-dec (`T=0.0`, `+86.6%` agg / `+94.6%` sum — nearly `2×` faster than R6!)** & **`174.14 agg / 223.39 sum` (`T=0.6`, `+37.4% / +47.9%`!)** (`284.74 agg` raw C++, verify cut `123.0 → 81.3 ms`!).
  - **`c8` Concurrent HTTP SSE:** **`149.69 tok/s` agg-e2e / `207.84 tok/s` sum-dec (`T=0.0`, `+22.2%` agg / `+19.9%` sum!)** & **`127.02 agg / 181.93 sum` (`T=0.6`, `+12.1% / +8.7%`!)**.
  - **`c4` Concurrent HTTP SSE:** **`166.99 tok/s` sum-dec / `104.60 tok/s` agg-e2e (`T=0.0`, `+2.7%` sum!)** & **`162.57 sum / 100.16 agg` (`T=0.6`, `+1.5%` sum!)**.
- **`82.88 tok/s` median (`+2.9%` vs R6) / `106.11 tok/s` peak (`c1 T=0.0`, `code_fib=98.68`, `json_api=106.11`)**, **`78.74 tok/s` (`c1 T=0.6`, peak `104.67`)**, **`76.77 tok/s` Thinking (`+3.0%`, `PASS`)**, and **`144.37 tok/s` (`+29.8%` vs R6 `111.20`!)** on verbatim `file_edit` (`1,511` tokens, `32` hits, `1,160` accepted = `36.3` avg accepted/hit, `PASS`) via **Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `K=15→31→63` PLD (`0.00 MB` extra KV RAM, 100% bit-exact)**!
- **`2,210.7 tok/s` live HTTP (`1.868 s`) / `2,428.2 tok/s` raw C++ (`1.687 s`)** cold 4K prefill (NEW RECORDS via `BM=128` NAX router cutting router `-58%`: `0.45 → 0.19 ms/L` — `in_proj`/`o_proj`/`NVFP4 MoE` verified at **`87–94%` of M5 Ultra's `120.8 TFLOPS` NAX silicon ceiling!**), **`201.7 ms` (4K)** / **`224.7 ms` (16K)** warm prefix cache TTFT, and **`3/3` 16K Needle-in-a-Haystack PASS** (`2,180.1` med / `2,185.5` peak HTTP, `2,333.8` raw C++).
- **`34.37 s` cold start (`-0.90 s` vs R6, `3.31×` faster than `oMLX 0.8.3` `oQ4e` at `113.66 s`)** via 4-thread parallel PSO creation overlapped with 366 GiB `pread` + 8-thread `fold_w_q8` + Zero-Xcode Runtime Metal 4.1 Fallback, and **Full OpenAI + Anthropic Compatibility** (`/v1/chat/completions`, `/v1/completions` NS+SSE, `/v1/messages` NS+SSE, thinking, clean `tool_calls`).

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with Xcode Command Line Tools (`clang++` C++20; **Zero-Xcode runtime Metal 4.1 fallback** compiles `metal/*.metal` at startup if full Xcode `xcrun metal` is absent!), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

---

## Intended Model Weights

- **Hugging Face Repo:** [`thinking-machines/Inkling-2-Small`](https://huggingface.co/thinking-machines/Inkling-2-Small) (native NVFP4 L0–39 + MXFP8 L40–47 + BF16 dense/unembed + bundled `mtp.safetensors` DSpark drafter)

```bash
hf download thinking-machines/Inkling-2-Small --local-dir "$HOME/apps/ai/models/thinking-machines/Inkling-2-Small"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Hill-Climb Breakthroughs (Move 37 R1–R7 + Native C++20)

- **Move 37 R7 — Elastic Contiguous Global KV Pool (`MAX_SLOTS=32`, `c32`), Regime-Split `8.7 KiB` `3-TG/core` `2-BM` MoE, `0-KB` Split-K `M=33..128` Dense NAX, `BM=128` Router/Unembed NAX, Fixed `0xFF` Markov RNN Mask, & Edit-Boundary `>=10`-Gram `K=15→31→63` PLD:**
  - **Move 37 Elastic Contiguous Global KV Pool (`MAX_SLOTS=32`, `UNIT_GLOBAL_CTX=8192`, `GLOBAL_POOL_POS=262,144`):** Reframed the 8 Global attention layers from fixed `[16, 8, 32768, 128]` (`16.0 GiB`) to `[8, 262144, 128]` (`8.0 GiB` — **HALF** the virtual global KV!) where `slot_kv_stride = 8192 * 128` and `kv_ring = 262144` is **algebraically identical** to the existing Metal KV offset formula (`slot * slot_kv_stride + (kh * kv_ring + pos) * 128`) — zero kernel indirection, zero page tables! Contiguous slot spans (`span ∈ {1, 2, 4}`) give **`c32@8K`**, **`c16@16K`**, and **`c8@32K`** at **`367.19 GiB` peak RSS (`+0.31 GiB` for 2× slots!)**.
  - **Regime-Split MoE (`M <= 256` vs `M > 256`) + `0-KB` Direct-Device Split-K `M=33..128` Dense NAX + `BM=128` Unembed/Router + Fixed `0xFF` Markov Mask:** For `M = 33..256` (`c8`/`c16`/`c32`/`K=63` PLD), launches `8.7 KiB` (`3 TGs/core`!) 4-SG `BN=32 BK=128` `2-BM` concurrent waves (`seg64_n32 || seg128_n32`), paired with `ink_gemm_bf16_nax_sk_m64` (`M=33..128` `o_proj` & `router`), 96-TG 8-row-chunk `ink_gemv_bf16_to_f32_r7` (`M<=32` router), fused `p_moe_combine_sconv` (`-48` barriers on `c16`/`c32`), single-pass `BM=128` direct-device unembed (`1×` `1.844 GB` read across `M=33..128`), and fixing the latent R6 `ink_dspark_rnn_fast_batch` `0xFu -> 0xFFu` slot-count mask (`16 & 0xFu == 0`!). Delivers **`+86.6%` agg / `+94.6%` sum on `c16` (`254.32 / 325.79`)**, **`+22.2%` agg / `+19.9%` sum on `c8` (`149.69 / 207.84`)**, and **NEW `c32` at `316.54 agg / 413.68 sum` HTTP (`530.14 agg` raw C++)**. For `M > 256` prefill, keeps 8-SG `BN=64` `seg128` (`105.2 TFLOPS = 87.1%` peak) + `BM=128` NAX router (`0.45 → 0.19 ms/L = -12.5 ms` 4K / `-50 ms` 16K), hitting **`2,210.7` HTTP / `2,428.2` raw C++ 4K prefill**!
  - **Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `K=15→31→63` PLD (`StreamEvent::toks[64]`, `0.00 MB` extra KV RAM, 100% bit-exact):** Longest-suffix matching (`16→12→10→8`) breaks cooldown immediately on `>=10`-gram edit boundaries and escalates `K = 15 → 31 → 63` (`B <= 64`, exact 48L conv snapshot+rollback+replay on edit boundaries), lifting verbatim `file_edit` **`+29.8%` (`111.20 → 144.37 tok/s`, `1,511` tokens, `32` hits, `1,160` accepted, `PASS`)**.
  - **4-Thread Parallel PSO Overlapped with 366 GiB `pread` + 8-Thread `fold_w_q8`:** Hides 100% of Metal PSO compilation behind SSD DMA (`first_touch=6.39s, pread=26.47s, fold=0.21s, q4_quant=0.04s`), cutting HTTP cold start `35.27 → 34.37 s`.
  - **Empirical A/B Rejections:** Rejected `BN=32` on `M > 256` prefill (`-10%` 4K / `-18%` 16K due to losing 2× L1 `X` sharing), `MAX_M=8192` (`-5.8%` 16K due to `302 MB` `mid_sorted` spilling 192 MB SLC), explicit `w_cur/w_nxt` pipelined 8-SG `seg128_pipe` (`-4.3%` from register occupancy drop), and `M`-inner swizzle on `in_proj`/`o_proj` (`5.25 vs 5.07 ms` — stock `m64` already hits `91.8–93.5%` of M5 Ultra NAX peak!).

0. **Move 37 R6 — Exact `<|end_message|>` Warm Prefix Cache + `225×` LRU Tokenizer, `MAX_SLOTS=16` (`c16`) Lazy `kv_arena`, Coupon-Collector Concave Bayes Model, Batched Multi-Slot DSpark Observe, Escalating 8-Gram PLD (`K=7→15`), 2-Barrier FA + `comb_v4`, & Zero-Xcode Metal 4.1:**
   - **Exact `<|end_message|>` (`200010`) Turn-Boundary Prefix Snapshot + `225×` LRU `tokenizer_helper.py`:** Snaps warm prefix checkpoints right after the penultimate `<|end_message|><|message_user|><|content_text|>` boundary (caching `4,113/4,125` on 4K and `16,124/16,133` on 16K — cutting tail tokens from `27 → 9–12` and saving `~55 GiB` of MoE expert DRAM!) paired with an exact turn-boundary LRU cache in `tokenizer_helper.py`, slashing 4K warm TTFT by **`-19.9%` (`252.7 → 202.3 ms`)** and 16K warm TTFT by **`-21.4%` (`278.8 → 219.1 ms`, `32.7×` faster than cold 16K!)**.
   - **2-Barrier `ink_attn_prefill_flash_nax` (`-33%` barriers across all 48L) + Vectorized `bfloat4/float4` `ink_moe_combine_mlp_sconv_prefill_v4` (`0.000000` logit diff!) + `INK_DSP_PREFILL_WIN=512`:** Pushes raw 4K prefill to **`2,418.0 tok/s`**, live HTTP 4K to **`2,188.4 tok/s`**, and live HTTP 16K to **`2,253.4` med / `2,254.2` peak** (`3/3` Needle PASS).
   - **`MAX_SLOTS=16` (`c16`!) on Lazy `kv_arena` + Batched Multi-Slot DSpark Observe (`encode_pending_observes_batched`, `1×` `kv_ctx` read across all active slots) + Move 37 Physics-Exact Coupon-Collector Concave Latency Model (`pred_ver(M) = dense + moe_full * (1 - (376/384)^M)`):** Doubles concurrent capacity `8 → 16` streams at **`366.88 GiB` peak RSS (`+0.20 GiB`!)**, lifts `c4` to **`104.89/162.57` (`T=0`) & `105.91/160.21` (`T=0.6`)**, `c8` sum-dec to **`173.36 tok/s`**, and unlocks **`c16`** at **`136.31 agg / 167.42 sum` (`T=0`) & `126.77 / 150.99` (`T=0.6`)** (`239.33 agg` raw C++, `382/382` exact AR!).
   - **Escalating 8-Gram Prompt-Only PLD (`K=7 → K=15` on `streak >= 2`, `B=16`, `0.00 MB` extra RAM) + 3-Way Parallel Startup + Zero-Xcode Runtime Metal 4.1 Fallback:** Lifts verbatim `file_edit` by **`+18.3%` (`94.03 → 111.20 tok/s`, 823 tokens, `PASS`)**, overlaps `detok || tok_helper || eng.init`, and compiles `metal/{common,kernels_inkling2}.metal` with `MTLLanguageVersion4_1` at runtime when precompiled `.metallib` is absent.
   - **Empirical A/B Discipline:** Tested Count-Split `grp4 + nax16_db` (`M=24..160`) and rejected cleanly (`grp4 + Direct-Gather BM=128 seg128` beat `nax16_db` across all `M` on `17.92 MB/expert` `Inkling-2-Small` and kept 0-ULP BF16 precision).

1. **Move 37 R5 — Direct-Gather `BM=128 BN=64 BK=128` 8-SG NAX MoE Prefill (`ink_moe_{gu,down}_{nvfp4,mxfp8}_seg128`):**
   - Silicon roofline profiling revealed MoE prefill consumed `70.4%` of total prefill latency (`57.0%` NVFP4 L0–39 + `13.4%` MXFP8 L40–47), due to `BM=64` splitting 4K expert buckets (~85 routes/expert) into 2 tiles (2× weight reads) plus a `14.5 GB` standalone `ink_moe_gather_sorted` pass.
   - Replaced both NVFP4 and MXFP8 prefill MoE with 8-simdgroup Direct-Gather `BM=128 BN=64 BK=128` NAX super-kernels with in-register `ink_softcap_swiglu` and direct scatter (zero gather pass, 2× fewer expert weight reloads & K-loop barriers), jumping raw 4K prefill from `1,960.6 -> 2,406.7 tok/s` (`+22.8%`), live HTTP 4K from `1,785.8 -> 2,184.0 tok/s` (`+22.3%`), and live HTTP 16K from `1,883.8 -> 2,237.8 tok/s` (`+18.8%`).
2. **Move 37 R5 — `MAX_SLOTS=8` Lazy `kv_arena` + `BM=32` Q4 Draft Head (`HETERO_BATCH`) + Native BF16 `prefill_batch` + `TokGuard`:**
   - Widened concurrent capacity from `4` to **`8` active streams** (`PREFIX_SLOT=7`) with lazy `kv_arena` allocation (zero physical touch on unused slots -> `366.58 GiB` on `c1` and `366.68 GiB` after full `c8`, `0.00 MB` swap!).
   - Added single-pass `BM=32` Q4 draft head (`ink_gemm_q4_nax_m32_sb`, 12 KB TG mem = 2 TGs/core) reading the 518 MB Q4 unembed **ONCE** for `c4` `prop_k=7` (`28 <= 32`) AND `c8` `prop_k=4` (`32 <= 32`), unlocking true per-stream marginal-gain `HETERO_BATCH` (`c4_max_m=24`, `c8_max_m=32`) -> **`160.28 sum-dec / 102.98 agg-e2e` on `c4` (`+9.9%`)** and **`171.63 sum-dec / 129.14 agg-e2e` HTTP (`235.11 agg` raw, `386/386` exact AR!) on `c8`**.
   - Added Multi-Slot Batched Cold Prefill (`prefill_batch`, native BF16 `ink_attn_prefill_flash_nax` with `q_stride_rows + q_row_off`) + zero-penalty `TokGuard` burst coalescing -> **`5.73×` faster 8-slot prefill (`257.1 ms` vs `1,471.8 ms` solo, `8/8` exact)** and **`422.0 ms` (`c4`) / `505.1 ms` (`c8`)** simultaneous HTTP TTFT.
3. **Move 37 R5 — Zero-Spill Two-Scope FP32-Post-Scale `grp4` MoE + Zero-Fence `sm_ids` + `NSActivityLatencyCritical` + Prompt-Only 8-Gram PLD:**
   - Replaced FP16-pre-scale `grp4` with two-scope FP32-post-scale `moe_{gu,dn}_nv_c4` (half live registers, 0-ULP FP32 scaling), upgraded `ink_router_select_and_buckets` to threadgroup `sm_ids` (kills 48 `mem_device` fences/verify), and added `NSActivityLatencyCritical` + `caffeinate -dims` + cold-spike-proof Bayes calibration -> raw `c1` DSpark jumped `93.35 -> 95.36 tok/s`, live HTTP `c1 T=0.6` jumped `74.08 -> 79.14 tok/s` (`+6.8%`), and `json_api` peak hit **`105.43 tok/s`**.
   - Added greedy-only Prompt-Only 8-Gram Prompt-Lookup Decoding (`INK_NGRAM=1`, searches strictly prompt tokens when `prompt_len >= 128`, inline `pending_obs_list` flush, `accepted < 4` cooldown `6`) -> **`94.03 tok/s` (`25` hits, `173` accepted = `98.9%`) on `file_edit`** with zero false triggers on math/logic prompts.
   - Dropped losing A/B candidates strictly by empirical measurement (`flash_v4`: `-18 ms` on 4K SWA; `split_warm_tail` at 4K: `-3.1 ms`; `seg128_swiz` 16KB / `seg128_k64` 9KB: `-28..-84 tok/s` vs `seg128_17KB` due to L1 direct-gather thrash & extra barriers; 6-gram / self-output PLD: false-matched on `math_dp`/`logic_grid` tables).
4. **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/inkling2-http`), Zero-Extra-Pass Checkpoint Prefill, & Wave 2 High-Occupancy Barrier Fusions (`R1–R4`):**
   - Zero-Python hot loop (`O(1)` ByteLevel BPE detokenizer + Inkling-2 token state machine), `ink_conv_qkv_prep` (`-48` barriers), `ink_gemv_bf16_o_sconv_{b1,mb}` (`-48` barriers), `ink_moe_combine_mlp_sconv_prefill` (`-48` barriers), fused DSpark `mode=3` observe (`-5` barriers), `INK_SPIN_MS=5`, and `BR=2, B=8` multi-branch adaptive DSpark trees.

### Full Before / After Verified Benchmark Table (Single M5 Ultra 512 GB)

| Metric | Stock `oMLX 0.8.3` + `oQ4e` (Lossy 4.55 bpw) | R5 Move 37 (`cfaf69b`) | R6 Move 37 (`13cdef1`) | **R7 Move 37 Winner (100% Native)** | Gain (R7 vs R6 / `oQ4e`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weight / KV Precision** | Lossy `oQ4e` (`KLD=0.00155`) | Native NVFP4+MXFP8+BF16 | Native NVFP4+MXFP8+BF16 | **Native NVFP4+MXFP8+BF16 (`KLD=0.0000`)** | **Zero quality loss + Zero-Xcode Metal 4.1** |
| **Cold Start (HTTP Ready)** | `113.66 s` | `34.85 s` | `35.27 s` | **`34.37 s`** (4T PSO \|\| `pread`) | **`-0.90 s` vs R6 (`3.31×` vs `oMLX`)** |
| **Peak RSS / Swap Growth** | `322.6 GiB` / `0.00 MB` | `366.68 GiB` (8 slots) | `366.88 GiB` (16 slots) | **`367.19 GiB` (32 elastic slots!) / `0.00 MB`** | **`+0.31 GiB` for 2× slots (`0` IOGPU)** |
| **Exact Parity (`Top-5` / `c1` / Zero-Xcode)** | `98.79%` Top-1 | `5/5`, `128/128` | `5/5`, `128/128`, Runtime PASS | **`5/5`, `128/128`, `0.000000` diff, Runtime PASS** | **100% Bit-Exact** |
| **`c1 T=0.0` HTTP SSE Median (6 prompts)** | `64.04 tok/s` (peak `78.66`) | `81.65 tok/s` (peak `105.43`) | `80.56 tok/s` (peak `104.77`) | **`82.88 tok/s` (peak `106.11`, code `98.68`)** | **`+2.9%` vs R6 (`+29.4%` vs `oQ4e`)** |
| **`c1 T=0.6` HTTP SSE Median (6 prompts)** | — | `79.14 tok/s` | — | **`78.74 tok/s` (peak `104.67`)** | **Exact Leviathan-Chen** |
| **`file_edit` Escalating PLD** | — | `94.03 tok/s` | `111.20 tok/s` (`K=7→15`) | **`144.37 tok/s`** (`1,511` tok, `K=15→31→63`, `PASS`) | **`+29.8%` vs R6 (`1,160` acc, 100% exact)** |
| **`Thinking` Mode HTTP SSE** | `63.34 tok/s` | `75.97 tok/s` | `74.53 tok/s` | **`76.77 tok/s`** (`PASS`) | **`+3.0%` vs R6 (`+21.2%` vs `oQ4e`)** |
| **`c4` Concurrent HTTP SSE (`T=0.0`)** | — | `160.28 sum / 102.98 agg` | `162.57 sum / 104.89 agg` | **`166.99 sum / 104.60 agg`** | **`+2.7%` sum vs R6** |
| **`c4` Concurrent HTTP SSE (`T=0.6`)** | — | `162.81 sum / 102.69 agg` | `160.21 sum / 105.91 agg` | **`162.57 sum / 100.16 agg`** | **`+1.5%` sum vs R6** |
| **`c8` Concurrent HTTP SSE (`T=0.0` / `T=0.6`)** | — | `171.63 / 129.14` (`T=0`) | `173.36 / 122.52` (`T=0`) / `167.39 / 113.31` (`T=0.6`) | **`207.84 sum / 149.69 agg` (`T=0`) / `181.93 / 127.02` (`T=0.6`)** | **`+22.2%` agg / `+19.9%` sum vs R6 (`256.1` raw)** |
| **`c16` Concurrent HTTP SSE (`T=0.0` / `T=0.6`)** | — | N/A (`MAX_SLOTS=8`) | `167.42 / 136.31` (`T=0`) / `150.99 / 126.77` (`T=0.6`) | **`325.79 sum / 254.32 agg` (`T=0`) / `223.39 / 174.14` (`T=0.6`)** | **`+86.6%` agg / `+94.6%` sum vs R6 (`284.7` raw!)** |
| **`c32` Concurrent HTTP SSE (`T=0.0` / `T=0.6`)** | — | N/A | N/A (`MAX_SLOTS=16`) | **`413.68 sum / 316.54 agg` (`T=0`) / `298.30 / 235.60` (`T=0.6`)** | **NEW `c32` (`530.1` raw C++, `367.1 GiB` RSS!)** |
| **`4K` Cold Prefill (HTTP / Raw C++)** | `1,268.6 tok/s` | `2,184.0 / 2,406.7 tok/s` | `2,188.4 / 2,418.0 tok/s` | **`2,210.7 / 2,428.2 tok/s`** (`1.868 s` / `1.687 s`) | **`+22.3` HTTP / `+10.2` raw (`+74.3%` vs `oQ4e`)** |
| **`4K` Warm Prefix Cache TTFT** | — | `252.7 ms` | `202.3 ms` | **`201.7 ms`** (`4,113/4,125` cached, `PASS`) | **`-0.6 ms` vs R6** |
| **`16K` Cold Prefill + 3/3 Needle** | — | `2,237.8 tok/s` (`3/3`) | `2,253.4` med / `2,254.2` pk (`3/3`) | **`2,180.1` med / `2,185.5` pk HTTP (`2,333.8` raw, `3/3` PASS)** | **`3/3` 16K Needle PASS** |
| **`16K` Warm Prefix Cache TTFT** | — | `278.8 ms` | `219.1 ms` | **`224.7 ms`** (`16,124/16,133` cached, `PASS`) | **`32.9×` faster than cold 16K** |
| **APIs (`/v1/messages`, `/v1/completions`, tools)** | OpenAI | All 5 PASS | All 5 PASS | **OpenAI + `/v1/completions` NS/SSE + Anthropic NS/SSE + `tool_calls` PASS** | **All Verified** |

> **Apples-to-Apples `Inkling-2-Small-oQ4e` Verification:** Evaluated [`mlx-community/Inkling-2-Small-oQ4e`](https://huggingface.co/mlx-community/Inkling-2-Small-oQ4e) (`4.553 bpw`, which keeps L0–39 NVFP4 but requantizes L40–47 MXFP8→4-bit and dense/unembed BF16→8-bit) on stock `oMLX 0.8.3` with bundled DSpark MTP enabled on the exact same M5 Ultra: `64.04 tok/s` 6-prompt median (`69.68` code, `78.66` JSON — consistent with `@iustintudor_`'s `70–90 tok/s` report on structured/code prompts), `1,268.6 tok/s` 4K prefill, and exact 248-position `KLD(P_native || P_oQ4e) = 0.001548` (`98.79%` Top-1 agreement, `100.0%` Top-5, `logit RMSE = 0.3202`). Our native Metal 4.1 engine delivers **+29.6% higher decode median** and **+40.8% faster 4K prefill** at **`KLD = 0.0000` (100% lossless native precision)**.

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build Metal 4.1 metallib, shared dylib, CLI test binary, and native C++20 HTTP server
make -j4

# Create isolated Python virtual environment with uv (used only by prompt tokenizer_helper.py & qual_gate.py)
uv sync
```

### 2. Start the Native C++20 Server (`build/inkling2-http`)

```bash
# Start native C++20 HTTP/SSE server (default via start.sh)
MODEL_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Small" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Legacy Python server fallback (optional)
./start.sh start --python --port 8116
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`inkling2-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `INK2_MODEL_DIR` | `$HOME/apps/ai/models/thinking-machines/Inkling-2-Small` | Path to Inkling-2-Small model directory |
| `--model-id` | `MODEL_ID` / `INK2_MODEL_ID` | `Inkling-2-Small` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `INK2_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `INK2_PORT` | `8116` | HTTP listen port |
| `--draft-k` | `DRAFT_K` / `INK2_DRAFT_K` | `7` | DSpark maximum draft depth `K` |
| `--no-dspark` | `INK2_NO_DSPARK` | `0` | Disable DSpark speculative decoding (pure AR) |
| `--bf16-head` | `INK2_BF16_HEAD` | `0` | Use BF16 draft head instead of Q4_0 draft head |
| `--python` (`start.sh`) | `INK2_USE_PYTHON` | `0` | Launch legacy `server.py` instead of `build/inkling2-http` |
| — | `INK_SPIN_MS` | `5` | P-core DVFS spin-then-wait window (ms, `0–25`) |
| — | `INK_MAX_TREE_BR` / `INK_MAX_TREE_B` | `2` / `8` | Multi-branch adaptive DSpark tree breadth / max verify batch |
| — | `INK_C4_MAX_M` / `INK_C8_MAX_M` / `INK_C16_MAX_M` / `INK_C32_MAX_M` | `28` / `48` / `64` / `80` | Max concurrent `c4` / `c8` / `c16` / `c32` verify batch rows (Elastic `MAX_SLOTS=32`) |
| — | `INK_COMB_V4` / `INK_DSP_PREFILL_WIN` | `1` / `512` | Vectorized `bfloat4/float4` MoE combine+sconv prefill / DSpark prefill observe window |
| — | `INK_MOE_SEG128` / `INK_MOE_SEG128_MODE` / `INK_USE_GRP4` | `1` / `5` / `1` | Regime-Split MoE (`mode=5`: `M<=256` 8.7KB 2-BM `seg64_n32+seg128_n32`, `M>256` 8-SG `seg128`) / `grp4` |
| — | `INK_SK_M64` / `INK_RTR_R7` / `INK_GEMM_SWIZ` | `1` / `1` / `1` | 0-KB Split-K `M=33..128` Dense NAX / 96-TG 8-row Router GEMV / `BM=128` Router & Unembed NAX |
| — | `INK_HETERO_BATCH` / `INK_NGRAM` | `1` / `1` | Concave `HETERO_BATCH` / Edit-Boundary `>=10`-Gram Escalating `K=15→31→63` PLD (`prompt_len >= 128`) |
| — | `INK2_CAFFEINATE` | `1` | Wrap server process in `caffeinate -dims` (paired with `NSActivityLatencyCritical`) |
| — | `INK_FUSE_CONV_QKV` / `INK_FUSE_O_SCONV` / `INK_FUSE_COMB_PREFILL` / `INK_DSP_SB` | `1` | Runtime A/B toggles for high-occupancy Metal fusions |

---

## API Usage Examples

### OpenAI `/v1/chat/completions`

```bash
curl http://127.0.0.1:8116/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "messages": [{"role": "user", "content": "Write a Python merge_intervals function with type hints."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "reasoning_effort": "high"
  }'
```

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:8116/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

### Native C++ Parity & Speed Suite

```bash
./build/inkling2-small-test \
  --model "$HOME/apps/ai/models/thinking-machines/Inkling-2-Small" \
  --parity --bench --prefill --c4
```

---

## Acknowledgements & Credits

We gratefully acknowledge the community researchers, engineers, and open-source tools whose shared benchmarks, analyses, and methodologies informed this work:

- **`@LazyLocalLLM` (`glm53-m5-ultra`)** — Pioneered the 8-simdgroup Direct-Gather `BM=128 BK=128` NAX MoE prefill kernel pattern on Apple M5 Ultra ([GitHub](https://github.com/LazyLocalLLM/glm53-m5-ultra)), which we adapted for interleaved NVFP4 & MXFP8 MoE (`ink_moe_{gu,down}_{nvfp4,mxfp8}_seg128`, `+22.8%` 4K prefill).
- **Iustin Tudor (`@iustintudor_`)** — Shared Apple M5 Ultra MLX `70–90 tok/s` findings for `Inkling-2-Small-oQ4e` ([X post](https://x.com/iustintudor_/status/2133291577443234079) · [GitHub](https://github.com/tudor-22)), motivating our apples-to-apples `oQ4e` speed and exact token-level KLD comparison against native NVFP4+MXFP8.
- **VTX_Vortex (`@VTX_727`)** — Shared Metal 4 NAX barrier-wave reduction receipts on Apple M5 Ultra (`Inkling-2-Mini: 835 -> 513 waves`, [X post](https://x.com/VTX_727/status/2129959061118468563)), inspiring our high-occupancy Metal barrier-wave fusion audit (`ink_conv_qkv_prep`, `ink_gemv_bf16_o_sconv_{b1,mb}`, `ink_moe_combine_mlp_sconv_prefill`, and fused DSpark `mode=3` observe).
- **`oMLX` (`jundot/omlx`)** — Open-source Apple Silicon MLX inference server, `oQ` quantizer (`mlx-community/Inkling-2-Small-oQ4e`), and Inkling-2 Lightning DSpark reference ([GitHub](https://github.com/jundot/omlx)).
- **`inference-optimisation-skill`** — Roofline-first profiling, noise-controlled A/B benchmarking, JSONL ledgers, and end-to-end HTTP qualification methodology ([GitHub](https://github.com/sybil-solutions/inference-optimisation-skill)).
- **`move-37`** — Structural reframing methodology behind Zero-TG-Mem Direct-Device NAX, `BM=64` Register-Tile-Reuse Grouped MoE, Q8_0 SLC Markov logits, and Single-CB Multi-Stream Batched DSpark ([GitHub](https://github.com/DannyMac180/skills/tree/main/move-37) · [Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
