# Redundant KV-Cache Reads in `llama.cpp` CPU FlashAttention: Diagnosis, a Portable Grouped Split-KV Patch, and Measured Trade-Offs

*Technical Report — Public Edition (2026-12-16). Grounded in archived multi-CPU benchmarks on `llama.cpp` commit `7bc939427c7bb76d770e90d944790db5bc3eabfd` (single-TU `v2` patch [`grouped_single_tu_v2.diff`](../patch/grouped_single_tu_v2.diff) and separate-TU 7-file patch [`grouped-split-kv-7bc939427c7b.diff`](../patch/grouped-split-kv-7bc939427c7b.diff)) and verified after rebasing onto `master` commit `571cefad8a0a65ffe1301f55d919b841d0da36bb` ([`grouped-split-kv-master-571cefa.diff`](../patch/grouped-split-kv-master-571cefa.diff), preserving PR `#33664` workspace sizing and `-inf` masking semantics). Section 2.1 maps every table and section to its exact code variant and data source; Section 6 and the layer breakdown in Section 3 summarize an earlier AVX-512 prototype whose speculative-decoding harness is not included in this repository.*

---

## Abstract

In `llama.cpp` on CPU (`ggml/src/ggml-cpu/ops.cpp`), default FlashAttention (`-fa auto`, which enables CPU `FLASH_ATTN_EXT` for contiguous KV caches) repeatedly re-reads the key-value (KV) cache across grouped-query attention (GQA) heads and small batches. For single-token decoding (`neq1 = 1`), `use_split_kv_path` loops over query heads independently, reading each KV head $G$ times (`4x` on `Llama-3.1-8B`, `7x` on `Qwen2.5-7B`). For small batches (`neq1 in 2..63`, below `GGML_FA_TILE_Q = 64`), dispatch falls back to a row-by-row loop reading each KV head $G \cdot N$ times (`20x` for $N = 5$ on `Llama-3.1-8B`, `35x` on `Qwen2.5-7B`, `252x` / `441x` at $N = 63$). Consequently, **default `-fa auto` at 32K context (`t = 8`, 3 interleaved launches on `7bc9394`) is `1.22x–1.47x` slower on plain 1-token decoding (`tg64`) and `5.08x–5.51x` slower on `pp5` (`6.62x–7.95x` on `pp63`) than disabling FlashAttention (`-fa 0`)**. Note on server applicability: the `tg64` and `ppN` throughput figures in this report come from `llama-bench`; `V_N` uses a separate full-logit probe (Section 5.5), Section 7 also quotes `llama-perplexity` wall times, and Sections 3 and 6 quote an earlier prototype harness. Server throughput has not been measured. On `571cefa`, `llama-server` defaults to `n_parallel = -1` (auto), which can select 4 slots and re-enable a unified KV cache (`kv_rows != nullptr`, `tools/server/server.cpp`) even with `-no-kvu` alone; for a single-slot CPU server with contiguous KV, pass `llama-server -m model.gguf -ngl 0 -np 1 -no-kvu -fa on` (activation also requires `neq3 == 1`, `nek1 >= 512`, `neq1 in 1..63`, matching `F16`/`F32` K/V, and GQA for `neq1 == 1`).

We present a minimal, architecture-independent grouped split-KV patch (`7 files`: `CMakeLists.txt`, `flash-attn-grouped.cpp`, `ggml-cpu.c`, `ops.cpp`, `ops.h`, `spacemit/ime.cpp`, and `tests/test-backend-ops.cpp`; zero ISA intrinsics, `0` `-Wsign-compare` warnings, single-source workspace sizing across `ggml-cpu.c` and `spacemit/ime.cpp`, `64 MiB` shared-partials cap, `MHA n = 1` preserved on `one_chunk`, `-inf` masking select matching `#33664`, ARM SVE guard) that generalizes `use_split_kv_path` to `neq1 in 1..63` using existing `simd_gemm` and `ggml_vec_*`. For each KV head, the kernel streams each thread's KV slice **once per tile of up to `Q_TILE_SZ = 64` grouped queries**, reducing full-mask logical KV passes from $G \cdot N$ to $P = \lceil G \cdot N / 64 \rceil$ — up to a **`64x` logical KV pass reduction** (e.g. `G = 4, N = 16`; `1` pass whenever $G \cdot N \le 64$, such as `N = 1` and `N = 5` on `Llama-3.1-8B` and `Qwen2.5-7B`; `4` and `7` passes at `N = 63` instead of `252` and `441`, a `63x` logical pass reduction; this measures logical KV passes, not application speedup). Placing the grouped kernel in its own translation unit (`ggml/src/ggml-cpu/flash-attn-grouped.cpp`) resolves a GCC 14.2 inlining-budget side effect in `ops.cpp` that slowed `pp512` prefill by `2.86%–3.88%` on 2-channel `EPYC 4564P`, restoring **exact `2,279 / 2,279` (`native`) and `2,241 / 2,241` (`pure AVX2`) instruction parity** in `ggml_compute_forward_flash_attn_ext_tiled` (`0` out-of-line `simd_gemm` calls on both `7bc9394` and `571cefa`).

Across controlled three-launch interleaved `llama-bench` measurements on the single-TU `v2` patch (`7bc9394`, `32K`, `t = 8`, FP16 KV, `Q4_K_M`, zero `[min, max]` interval overlap across all 32 `tg64` and `pp2..pp63` cells):
1. **Plain 1-token decoding (`tg64`):** Grouped `-fa auto` achieves **`1.333x` (`Llama-3.1-8B`) and `1.441x` (`Qwen2.5-7B`)** over `stock -fa auto` on 2-channel consumer `AMD EPYC 4564P` (`46.2–46.5 GB/s`), and **`1.450x` (`1.37x` excluding one noisy `stock` launch) / `1.986x`** on 12-channel server `AMD EPYC 9655P` (`118–124 GB/s`)—also strictly outperforming `-fa 0` at `32K` (`1.030x–1.185x` on `4564P`, `1.133x–1.353x` on `9655P`, zero overlap) while avoiding `-fa 0`'s **`+1.70 to +1.99 GiB` extra peak RSS** and **`20.6%–35.9%` lower `pp512` throughput (`+25.9%–56.1%` longer wall time)** at `32K`.
2. **Small batches (`pp2..pp63`), non-GQA MHA (`G = 1`), and `t = 16`:** In the 3-launch matrix (`v2`), gains reach **`3.90x–14.63x`** (`4564P`) and **`4.76x–15.60x`** (`9655P`; `14.57x` at `pp63` excluding noisy launch 3) over `stock -fa auto` (`1.21x–2.35x` over `-fa 0`). In single-launch follow-ups (`v2`), `t = 16` (`8 cores x 2 SMT`) gains **`3.09x–12.89x`** at `32K` (`+0.01 to +1.93 MiB` peak RSS delta), and non-GQA MHA `Qwen1.5-1.8B-Chat` gains **`1.20x–4.55x`** on `pp2/3/5` (`d = 2K..32K`). A standalone full-logit verification probe (`batch.logits[0..N-1] = 1`, `Llama-3.1-8B`, `EPYC 9655P`, `pos = 32000`, `REPACK=OFF`, `v2`) shows `lm_head` adds only **`+2.19%` (`N = 5`) to `+2.83%` (`N = 8`)**, giving **`7.013x` full-logit `V_5` verification speedup** (`1,766.44 -> 251.88 ms`, `V_5 / V_1 = 1.809x`).
3. **Quality and bitwise invariance (`llama-perplexity` & `cb_eval`, `v2`):** Paired official WikiText-2 `llama-perplexity` (`-c 2048 -b 32 -ub 32 --chunks 8` and `-b 5 -ub 5 --chunks 2`, `-fa on`) shows **no statistically significant quality shift** on the two 8-chunk evaluations (`Llama-3.1-8B b=32`: `5.8777 -> 5.8833`, `+0.095% +/- 0.058%` SE, `t = +1.65`, `df = 7`, `p = 0.14`; `Qwen2.5-7B b=32`: `5.4198 -> 5.4125`, `-0.135% +/- 0.134%` SE, `t = -1.01`, `df = 7`, `p = 0.35`; `Llama-3.1-8B b=5`: `8.1308 -> 8.1103`, `-0.252%` over 2 chunks). Under `REPACK=OFF`, at two intra-block starting positions (`pos = 32000, 32029`), `v2` produces **exact `0.000e+00` logit diffs on `10/10` batch slots (`0..4`)** and **`552/553` matched slot-0 `cb_eval` callback entries** (`552/552` after excluding `node_1`, a `GET_ROWS` entry; internal nodes compared on slot 0 only, logits on all 5 slots), whereas `stock` diverges by `0.30–0.50` logits everywhere; at a cross-256-token boundary start (`pos = 32253`, `nek1: 32256 -> 32512`), Layer-0 `FLASH_ATTN_EXT` shifts by `3.73e-8` max abs diff across `4,096` elements (first differing element: `3.50e-10`, `3` FP32 ULP; logits `0.31–0.43`, `argmax 5/5`, `0/5` bitwise equal).
4. **Verification on rebased `571cefa` & remaining limitations:** The final 7-file rebased patch on `571cefa` passes `reproduce.sh --mode quick` end-to-end with a saved verification summary and raw log excerpts in [`../results/ryzen_ai9_365_571cefa_verification.json`](../results/ryzen_ai9_365_571cefa_verification.json) (exact pass counts, multi-concurrency runs, `zmm = 0`, `flash_attn_ext_tiled` parity, mutation dispatch proof, and standalone CPU mixed-tile masked-`NaN` K check). Full `llama-bench` matrices were not re-run on `571cefa`; pure AVX2 (`zmm = 0`) throughput on 12-channel `EPYC 9655P` (`7bc9394` earlier single-TU build) hit `0.974x` on `Llama tg64` (`6.01x` on `pp5`, `1.44x` on `Qwen tg64`; `1.41x / 9.05x` on 2-channel `4564P`); quantized KV (`Q8_0`/`Q4_0`), `neq3 > 1`, `kv_rows != nullptr` (default `llama-server`), and ARM64 / RISC-V hardware remain unsupported or untested.

---

## 1. Introduction

On consumer and workstation CPUs, autoregressive LLM decoding is memory-bandwidth bound: each generated token streams quantized weights and the full KV cache through DRAM. For `Llama-3.1-8B-Instruct` in `Q4_K_M` (`~4.9 GB` weights) with an FP16 KV cache (`131,072 bytes/token`), a `32,768`-token context adds `4.29 GB` (`4.00 GiB`) of KV state and a `65,536`-token context adds `8.59 GB` (`8.00 GiB`). Every avoidable re-read of the KV cache translates directly into lost tokens per second—both in **ordinary 1-token generation** and in **small-batch / speculative verification**.

Auditing `ggml/src/ggml-cpu/ops.cpp` shows that `llama.cpp`'s default CPU FlashAttention path (`-fa auto` on contiguous KV caches) re-reads each KV head $G$ times during plain 1-token decoding and $G \cdot N$ times during small-batch (`2 <= N <= 63`) decoding. At `32K` (`t = 8`, 3 interleaved launches on `7bc9394`), `-fa auto` is **`1.22x–1.47x` slower** on plain `tg64` and **`5.08x–5.51x` slower** on `pp5` (`6.62x–7.95x` on `pp63`) than `-fa 0`, because non-fused `MUL_MAT` shares KV reads across $G$ and $N$ while paying `+1.70 to +1.99 GiB` extra peak RAM and `20.6%–35.9%` lower `pp512` throughput (`+25.9%–56.1%` longer wall time). On our earlier AVX-512 speculative-decoding prototype (Section 6), the same `pp5` collapse pushed CPU speculative decoding below plain autoregressive decoding (`0.65x`).

**Important default-server scope note:** The `tg64` and `ppN` throughput figures below come from `llama-bench`; `V_N` uses a separate full-logit probe (Section 5.5). Server throughput has not been measured. On `571cefa`, `llama-server` starts with `n_parallel = -1` (auto, `common/arg.cpp`), and `tools/server/server.cpp` can select `4` slots and re-enable `kv_unified = true` even when `-no-kvu` is passed alone. When row lists are enabled (`src/llama-graph.cpp`), `FLASH_ATTN_EXT` receives a non-null `kv_rows` index tensor (`src[5]`), where neither upstream `use_split_kv_path` nor our grouped split-KV path activates. For a single-slot CPU server with contiguous KV (`kv_rows == nullptr`), pass `llama-server -m model.gguf -ngl 0 -np 1 -no-kvu -fa on` (activation also requires eligible tensor shapes and types: `neq3 == 1`, `nek1 >= 512`, `neq1 in 1..63`, matching `F16` or `F32` K/V, and GQA for `neq1 == 1`).

### What This Report Claims—and Does Not Claim

**Contributions:**
1. **Code-level root-cause diagnosis** of redundant KV reads in `llama.cpp` CPU `FLASH_ATTN_EXT` and 3-launch quantification of the `-fa auto` vs. `-fa 0` trade-off (throughput, `pp512` prefill latency, and kernel `ru_maxrss` peak memory).
2. **A hardened, portable 7-file patch (zero ISA intrinsics):** single-source workspace sizing across `ggml-cpu.c` and `spacemit/ime.cpp`, `64 MiB` shared-partials cap, `-inf` masking select matching `#33664`, `0` `-Wsign-compare` warnings, separate translation unit (`flash-attn-grouped.cpp`) preserving `flash_attn_ext_tiled` instruction parity, and saved `test-backend-ops` + mutation-dispatch verification on `571cefa`.
3. **Controlled cross-CPU `llama-bench` & full-logit verification characterization (`v2` on `7bc9394`):** 3-launch non-overlapping intervals on 2-channel consumer `EPYC 4564P` and 12-channel server `EPYC 9655P` (`Llama-3.1-8B`, `Qwen2.5-7B`), plus single-launch non-GQA MHA (`Qwen1.5-1.8B-Chat`), batches `2..63` at `t = 8` and `16`, paired WikiText-2 `llama-perplexity`, direct full-logit `V_1/3/4/5/8` timing, and `cb_eval` bitwise invariance across `552` float nodes & all `5` slots.

**Explicit non-claims:**
- We do **not** claim algorithmic novelty for grouped GQA/batch KV traversal (previously explored in Hydragen on GPU and proposed for `n = 1` GQA in open `llama.cpp` PR `#13319`).
- We do **not** claim that the 32K `llama-bench` tables were re-measured on `571cefa`; Section 2.1 documents the exact code variant behind every table.
- We do **not** claim acceleration under default `llama-server` unified KV cache (`kv_rows != nullptr`), quantized KV (`Q8_0`/`Q4_0`), multi-sequence batches (`neq3 > 1`), or long-prompt prefill (`neq1 >= 64`).
- We do **not** claim unconditional cross-256-boundary bitwise invariance under `REPACK=OFF`; we measure exact `0.0` invariance at two intra-block starts and quantify the `3.73e-8` max shift (`3` FP32 ULP at first differing element) when crossing a 256-token KV alignment boundary.

---

## 2. Notation, Equal-Footing Protocol, and Code-Variant Provenance

- **Single-token step (`n = 1`):** one autoregressive forward pass (`tg64` in `llama-bench`).
- **Small prompt/verify batch (`N`):** `llama-bench -p N` computes `lm_head` only for the last token (`common_batch_get_one`); real speculative verification computes logits for **all `N` tokens** (`batch.logits[0..N-1] = 1`, denoted `V_N`). We report both and directly measure the `all_logits` vs `last_logit_only` delta (`+2.19%` at `N = 5`, Section 5.5).
- **Verification cost ratio ($R$):** from `llama-bench`, $R_{\text{pp5}} = 5 \cdot \text{tg64} / \text{pp5}$; from direct full-logit timing, $R_{\text{full}} = V_5 / V_1$.
- **GQA geometry:** $H_q$ query heads, $H_{kv}$ KV heads, group ratio $G = H_q / H_{kv}$, head dimension $D = D_K = D_V$.

### 2.1. Exact Code-Variant Provenance Across Sections

Because the implementation evolved from a single-file `ops.cpp` patch (`v2`) to a separate translation unit (`flash-attn-grouped.cpp`) and then rebased onto `571cefa`, the table below maps every dataset in this report to its exact code variant and whether its patch/JSON is included in this repository:

| Code Variant | Base `llama.cpp` Commit | Patch Included in `patch/` | What Was Measured on This Variant |
| :--- | :---: | :---: | :--- |
| **Single-TU `v2`** (5 files in `ops.cpp`, `+452/-72`) | `7bc939427c7b` | Yes ([`grouped_single_tu_v2.diff`](../patch/grouped_single_tu_v2.diff)) | Primary 3-launch 32K matrix (§5.1), MHA & `t=16` sweeps (§5.2), full-logit `V_N` (§5.5), `cb_eval` bitwise probe & WikiText-2 `llama-perplexity` (§7) |
| **Separate-TU `fix`** (intermediate separate-TU build, `sha256: d9442fca...`, before workspace helper deduplication) | `7bc939427c7b` | No *(historical intermediate)* | GCC 14.2 `-fopt-info-inline-all` & `EPYC 4564P` `pp512` recovery + `-ub 63/60` prefill at `d = 32768` (`epyc_4564p_gcc_codegen_and_ub_sweep.json`, §8.1–8.2) |
| **Separate-TU `final`** (7 files, `flash-attn-grouped.cpp`, single-definition workspace helper, `sha256: bb09cd9e...`) | `7bc939427c7b` | Yes ([`grouped-split-kv-7bc939427c7b.diff`](../patch/grouped-split-kv-7bc939427c7b.diff)) | Exact `2,279/2,279` + `2,241/2,241` disassembly parity, `6,177/6,177` native + pure AVX2, `EPYC 4565P` 3-round `Llama-3.2-1B` check, and `EPYC 4564P` cold-start 32K `-ub 60` sweep (§8.1–8.2) |
| **Rebased final 7-file patch** (`-inf` mask select, renamed `grouped_chunk`, `+36` tests) | `571cefad8a0a` | Yes ([`grouped-split-kv-master-571cefa.diff`](../patch/grouped-split-kv-master-571cefa.diff)) | Local WSL2 verification summary with raw log excerpts (`reproduce.sh --mode quick`, multi-concurrency `test-backend-ops`, `zmm=0`, `flash_attn_ext_tiled` parity, mutation dispatch proof, and standalone CPU mixed-tile masked-`NaN` K check in [`../results/ryzen_ai9_365_571cefa_verification.json`](../results/ryzen_ai9_365_571cefa_verification.json)); no new `llama-bench` speed matrix |
| **Earlier 2-file portable build** (`+311/-30`, archived externally) | `7bc939427c7b` | No *(superseded by `v2`)* | Pure AVX2 (`zmm=0`) speed table (§5.3), `t = 4/8/16` thread sweep (§5.4), `Llama-3.2-1B` 32K (§5.1 note) |
| **Earlier AVX-512 prototype** (archived externally) | `483cab3dd913` | No *(prototype only)* | 32-layer attention breakdown (§3) and end-to-end speculative decoding with sparse-KV draft selectors (§6); harness not included in this repository |

---

## 3. Code-Level Diagnosis of `llama.cpp` CPU Attention

Auditing `ggml/src/ggml-cpu/ops.cpp` (`483cab3dd913`, `7bc939427c7b`, and `571cefad8a0a`) reveals three dispatch regimes inside `ggml_compute_forward_flash_attn_ext_f16`:

| Batch size `neq1` | Stock dispatch (`ops.cpp`) | Traversal structure | KV cache passes per KV head (`Llama-8B` / `Qwen-7B`) |
| :-: | :--- | :--- | :-: |
| `1` (`nek1 >= 512`) | `use_split_kv_path`: `!use_ref && !kv_rows && neq1 == 1 && neq3 == 1 && nek1 >= 512` | Splits KV across `nth` threads, then loops `for (q_head = 0; q_head < neq2; q_head++)`, scanning each KV chunk per query head | $G$ (`4x` / `7x`) |
| `2 .. 63` | Falls through both `use_split_kv_path` and `use_tiled` (`neq1 < 64`) | Distributes `nr = neq1 * neq2` rows across threads; each `(query_head, token)` row scans the full KV cache independently | $G \cdot N$ (`20x` / `35x` at $N=5$) |
| `>= 64` | `use_tiled`: `neq1 >= ggml_fa_tile_config::Q` (`64`) | Tiled GEMM-style kernel sharing KV tiles across 64 queries | `1x` per 64-query tile |

*Illustrative layer timing (measured with an earlier AVX-512 prototype on `483cab3dd913`; harness not included in this repository):* Direct 32-layer instrumentation on `Llama-3.1-8B` at `32K` (`EPYC 4565P`, `48.4 GB/s`) separated attention from non-attention (QKV/FFN/Norm) time:
- Earlier grouped AVX-512 kernel (`G*N <= 64`, 1 KV pass): `N = 1` attention **`124–126 ms`** (`+99–100 ms` non-attn); `N = 5` attention **`134–135 ms`** (`+115–116 ms` non-attn, only `+7%–8%` attention cost for `5x` tokens).
- Stock `use_split_kv_path` (`N = 1`): `194–203 ms` (`1.56–1.61x`).
- Tiled path lowered to `Q_TILE = 5` (`N = 5`): `738–929 ms` (`5.5–6.9x` — still loops over query heads individually and under-fills SIMD tile height).
- Stock row-by-row `one_chunk` (`N = 5`): **`1,410–1,440 ms`** (up to `1,970 ms`, **`10.5–14.6x`**).

---

## 4. Portable Grouped Split-KV Patch Architecture

The final 7-file patch ([`grouped-split-kv-master-571cefa.diff`](../patch/grouped-split-kv-master-571cefa.diff) for `571cefad8a0a`, and [`grouped-split-kv-7bc939427c7b.diff`](../patch/grouped-split-kv-7bc939427c7b.diff) for `7bc939427c7b`) modifies 7 files with zero ISA intrinsics:

1. **Single-source eligibility and workspace sizing (`ops.h`, `ops.cpp`, `ggml-cpu.c`, `spacemit/ime.cpp`):** Exposes `extern "C"` `ggml_compute_forward_flash_attn_ext_work_size(int n_tasks, const struct ggml_tensor * node)` and a single-definition `ggml_fa_grouped_per_thread_floats(...)` helper called identically by `ggml-cpu.c`, `spacemit/ime.cpp`, and `ops.cpp`. On `571cefa`, `prefill` sizing preserves the `+ (size_t) DK` (`k_tmp`) allocation added by PR `#33664` for quantized/asymmetric tiled prefill. `ops.cpp` also checks `params->wsize` defensively before dispatch.
2. **Bounded memory & safe eligibility guards:** Caps the shared partials buffer (`4 * H_q * N * (DV + 2) * nth`) at **`64 MiB`** (`67,108,864 B`): at `H_q = 32, N = 63, DV = 128`, `64` threads allocate `67,092,480 B` (passes) and the path falls back cleanly above `64` threads (`65+` threads = `68,140,800 B`); at `H_q = 64, N = 63, DV = 128`, `32` threads allocate `67,092,480 B` (passes) and it falls back above `32` threads (`33+` threads = `69,189,120 B`). Preserves **`MHA` single-token (`neq1 == 1 && neq2 == nek2`)** on `one_chunk`, disables the path under `#if defined(__ARM_FEATURE_SVE)` (where `simd-gemm.h` lacks an SVE kernel), enforces `DV % GGML_F32_EPR == 0` off x86, requires `kv_rows == nullptr` (leaving default `llama-server` unified KV cache on existing paths), supports contiguous `F16` and `F32` KV caches (`k->type == v->type`) including `ALiBi`, `softcap`, `bias`, and `sinks`, and retains `!use_ref` so `test-backend-ops` validates against the reference backend.
3. **Separate translation unit (`ggml/src/ggml-cpu/flash-attn-grouped.cpp`, `CMakeLists.txt`):** Places `ggml_compute_forward_flash_attn_ext_grouped_chunk` in its own translation unit. The kernel iterates over KV heads `ik2 = 0 .. nek2 - 1` and tiles the `n_grp = rk2 * N = G * N` queries sharing `ik2` into blocks of `Q_TILE_SZ = 64` (`for (q0 = 0; q0 < n_grp; q0 += 64)`). For each tile of up to `64` grouped queries, it reads the thread's KV slice (`ic_start .. ic_end`) **once**, applies explicit `-INFINITY` mask selection (`KQ[i] = (mask32[i] == -INFINITY) ? -INFINITY : KQ[i] + mask32[i]`, matching `#33664` in `ops.cpp` so masked `NaN`/`Inf` **K rows** cannot poison finite scores; behavior on non-finite **V rows** inside an active tile matches `use_tiled` and is not claimed immune), and reuses `ggml_cpu_fp16_to_fp32`, `simd_gemm`, `ggml_vec_*`, and `ggml_flash_attn_ext_reduce_partials`. Under a full mask, logical KV passes per KV head drop from $G \cdot N$ to $P = \lceil G \cdot N / 64 \rceil$:

   | Model (`G`) | Batch `N` | Stock KV passes / KV head (`G * N`) | Grouped Split-KV passes (`ceil(G * N / 64)`) | Pass reduction |
   | :--- | :-: | :-: | :-: | :-: |
   | `Llama-3.1-8B` (`4`) | `1` | `4` | **`1`** | `4x` |
   | `Qwen2.5-7B` (`7`) | `1` | `7` | **`1`** | `7x` |
   | `Llama-3.1-8B` (`4`) | `5` | `20` | **`1`** | `20x` |
   | `Qwen2.5-7B` (`7`) | `5` | `35` | **`1`** | `35x` |
   | `Llama-3.1-8B` (`4`) | `63` | `252` | **`4`** | `63x` |
   | `Qwen2.5-7B` (`7`) | `63` | `441` | **`7`** | `63x` |

   Isolating this kernel in its own TU prevents GCC 14.2 from hitting `--param max-inline-insns-auto` / `--param large-stack-frame-growth` inside `ops.cpp`, restoring exact instruction parity in `ggml_compute_forward_flash_attn_ext_tiled` (Section 8.1).
4. **Expanded regression suite (`tests/test-backend-ops.cpp`):** Adds `24` targeted cases (`bias_indexed` at `nb = 5, 17, 63`, `MHA`, multi-tile `GQA` at `kv = 768`) plus `12` boundary & edge-case tests on `571cefa` (`36` added cases total: `KV = 511/512`, `N = 63/64`, `G*N = 64/65`, unmasked non-tile tail `kv = 525`, 2nd-tile `-inf` SWA mask, and both sides of the `64 MiB` cap at `nth = 8`: `nh = 32` [`63.49 MiB`, grouped] vs `nh = 33` [`65.48 MiB`, fallback]). Because `test-backend-ops` runs on all backends (including GPU backends whose small-batch kernels do not special-case `NaN` in masked K rows), the mixed-tile masked-`NaN` K check (`masked_from = kv / 2 + 1 = 257` at `kv = 512, nb = 5, threads = 8`) is executed as a standalone CPU-only verification outside `test-backend-ops` and recorded in `results/ryzen_ai9_365_571cefa_verification.json`.
5. **Verified correctness:**
   - On `7bc939427c7b` (`grouped-split-kv-7bc939427c7b.diff`, [`../results/epyc_4565p_final_patch_verification.json`](../results/epyc_4565p_final_patch_verification.json)): `0` `-Wsign-compare` warnings, **`6,177 / 6,177` PASS** on native AVX-512 and pure AVX2 (`zmm = 0`), exact `2,279 / 2,279` (`native`) and `2,241 / 2,241` (`AVX2`) `flash_attn_ext_tiled` instruction parity.
   - On rebased `571cefad8a0a` (`grouped-split-kv-master-571cefa.diff`, `verified_commit 3dcb0bf`, `HEAD^{tree} e2f7c3c7`, `patch sha256 9ce2e5f6`, [`../results/ryzen_ai9_365_571cefa_verification.json`](../results/ryzen_ai9_365_571cefa_verification.json)): `reproduce.sh --mode quick` passed end-to-end with `0` warnings, `0` `zmm` instructions on pure AVX2, exact `2,711 / 2,711` normalized mnemonic parity (`0` out-of-line `simd_gemm` calls) in `flash_attn_ext_tiled`, **`6,282 / 6,282` PASS** on native AVX-512 (`TEST_ARG_HARDWARE_CONCURRENCY=6, 16, 18` -> `3, 8, 9` backend threads) and pure AVX2 (`TEST_ARG_HARDWARE_CONCURRENCY=16`), a mutation test (`+1.0f` in `VKQ32` at `8` threads) failing **`1,601 / 6,282`** cases while proving exact `64 MiB` boundary dispatch (`nh = 32` [`63.49 MiB`]: `FAIL`; `nh = 33` [`65.48 MiB`]: `OK`), and a standalone CPU-only mixed-tile masked-`NaN` K check (`masked_from = 257`, `kv = 512`, `nb = 5`, `8` threads) confirming `nan_grp = 0` (`max_diff = 0.000e+00`) with `-INFINITY` select vs `nan_grp = 5,120` when reverted to `ggml_vec_add_f32` (with raw log excerpts saved in the JSON).

---

## 5. Benchmarks Across CPUs, Models, Modes, Batches, Threads, and Full-Logit Verification

We tested four AMD EPYC processors (`llama.cpp 7bc939427c7b`, pinned physical cores, FP16 KV, `Q4_K_M`; see Section 2.1 for exact patch variants):
- **Consumer 2-channel `EPYC 4564P`** (Zen 4, `L3 = 64 MiB`, `STREAM = 46.2–46.5 GB/s`): 3-launch intervals (`v2`), MHA & `t = 16` sweeps (`v2`), `Llama-3.2-1B` & pure AVX2 (earlier single-TU build), GCC 14.2 codegen audit, and `-ub` prefill sweeps.
- **Server 12-channel `EPYC 9655P`** (Zen 5 Turin, `L3 = 384 MiB`, `STREAM = 118–124 GB/s` in the 3-launch run): 3-launch matrix (`v2`), bitwise/full-logit probe (`v2`), `Llama-3.2-1B` & pure AVX2 (earlier single-TU build).
- **Consumer 2-channel `EPYC 4565P`** (Zen 5, `STREAM = 48.5–48.8 GB/s`): final 7-file patch verification (`6,177/6,177` native + AVX2, exact disassembly parity, 3-round `Llama-3.2-1B` check), `t = 4/8/16` sweep (earlier single-TU build), and earlier AVX-512 speculative prototype (§6).
- **Server 12-channel `EPYC 9654`** (Zen 4 Genoa): paired WikiText-2 `llama-perplexity` (`v2`) and `t = 4/8/16` sweep (earlier single-TU build).

### 5.1. Primary Result: Controlled 3-Launch Intervals at `32K` (`t = 8`, Single-TU `v2` on `7bc9394`)

Three separate `llama-bench` processes per arm (`-r 2`, cyclic arm order, stable `STREAM` before/after every round; raw data in [`../results/epyc_4564p_3launch_matrix.json`](../results/epyc_4564p_3launch_matrix.json) and [`../results/epyc_9655p_3launch_matrix.json`](../results/epyc_9655p_3launch_matrix.json)). Means and `[min, max]` intervals come from `summary.suite_a_intervals`, while printed ratios match the exact raw 3-launch `avg_ts` means (e.g. `9655P Qwen pp5` is `10.325038x -> 10.33x` from raw `avg_ts`, whereas `summary.suite_a_intervals` stores `10.3249x`). This matrix was measured on the single-TU `v2` patch (`grouped_single_tu_v2.diff`); Section 8.1 documents the separate-TU `flash-attn-grouped.cpp` fix for `pp512` codegen parity. **`[min, max]` intervals do NOT overlap on any of the 32 `tg64` and `pp2..pp63` cells**—establishing both `v2_auto > stock_auto` AND `v2_auto > stock_fa_off` on both machines and both models:

| CPU & Model (`G`) | Metric | `stock_auto` `[min, max]` or mean | `stock_fa_off` `[min, max]` or mean | `v2_auto` `[min, max]` or mean | `v2 / auto` | `v2 / fa_off` | `fa_off / auto` |
| :--- | :--- | :---: | :---: | :---: | :-: | :-: | :-: |
| **`4564P` `Llama-3.1-8B` (`4`)** | **`tg64`** | `[2.78, 2.83]` | `[3.62, 3.65]` | **`[3.73, 3.76]`** | **`1.333x`** | **`1.030x`** | `1.295x` |
| `4564P` `Llama-3.1-8B` (`4`) | `pp2 / pp3 / pp5` | `1.88 / 1.98 / 2.04` | `6.08 / 7.69 / 10.33` | **`7.35 / 10.26 / 15.65`** | **`3.90 / 5.17 / 7.69x`** | **`1.21 / 1.33 / 1.51x`** | `3.23 / 3.88 / 5.08x` |
| `4564P` `Llama-3.1-8B` (`4`) | `pp9 / pp17 / pp33 / pp63` | `2.05 / 2.09 / 2.10 / 2.10` | `11.96 / 14.65 / 16.08 / 16.68` | **`19.92 / 25.96 / 29.22 / 30.69`** | **`9.69 / 12.42 / 13.94 / 14.63x`** | **`1.67 / 1.77 / 1.82 / 1.84x`** | `5.82 / 7.01 / 7.67 / 7.95x` |
| `4564P` `Llama-3.1-8B` (`4`) | `pp512` *(single-TU v2, see §8.1)* | `[21.29, 21.57]` | `[17.02, 17.05]` | `[20.49, 21.07]` | `0.971x` (*see §8.1*) | **`1.223x`** | `0.794x` |
| **`4564P` `Qwen2.5-7B` (`7`)** | **`tg64`** | `[4.08, 4.12]` | `[4.98, 5.00]` | **`[5.90, 5.93]`** | **`1.441x`** | **`1.185x`** | `1.216x` |
| `4564P` `Qwen2.5-7B` (`7`) | `pp2 / pp5 / pp33 / pp63` | `2.41 / 2.54 / 2.86 / 2.78` | `8.37 / 14.00 / 20.26 / 20.79` | **`10.89 / 21.49 / 36.75 / 37.40`** | **`4.52 / 8.46 / 12.87 / 13.45x`** | **`1.30 / 1.53 / 1.81 / 1.80x`** | `3.47 / 5.51 / 7.09 / 7.47x` |
| `4564P` `Qwen2.5-7B` (`7`) | `pp512` *(single-TU v2, see §8.1)* | `[26.62, 26.94]` | `[20.80, 21.06]` | `[25.27, 26.04]` | `0.961x` (*see §8.1*) | **`1.231x`** | `0.781x` |
| **`9655P` `Llama-3.1-8B` (`4`)** | **`tg64`** | `[4.33, 5.23]` | `[6.22, 6.31]` | **`[7.11, 7.14]`** | **`1.450x`** | **`1.133x`** | `1.279x` |
| `9655P` `Llama-3.1-8B` (`4`) | `pp2 / pp3 / pp5` | `2.49 / 2.45 / 2.48` | `9.26 / 10.92 / 13.22` | **`11.86 / 15.30 / 21.61`** | **`4.76 / 6.25 / 8.73x`** | **`1.28 / 1.40 / 1.64x`** | `3.72 / 4.46 / 5.34x` |
| `9655P` `Llama-3.1-8B` (`4`) | `pp9 / pp17 / pp33 / pp63` | `2.54 / 2.60 / 2.66 / 2.67` | `14.31 / 16.71 / 17.57 / 17.68` | **`28.04 / 33.91 / 38.28 / 41.57`** | **`11.03 / 13.05 / 14.40 / 15.58x`** | **`1.96 / 2.03 / 2.18 / 2.35x`** | `5.63 / 6.43 / 6.61 / 6.62x` |
| `9655P` `Llama-3.1-8B` (`4`) | `pp512` *(prefill)* | `[25.05, 28.87]` | `[18.33, 18.38]` | `[28.55, 28.79]` | `1.040x` (ov) | **`1.562x`** | `0.666x` |
| **`9655P` `Qwen2.5-7B` (`7`)** | **`tg64`** | `[5.65, 5.69]` | `[8.29, 8.37]` | **`[10.93, 11.44]`** | **`1.986x`** | **`1.353x`** | `1.468x` |
| `9655P` `Qwen2.5-7B` (`7`) | `pp2 / pp5 / pp33 / pp63` | `2.79 / 2.90 / 3.30 / 3.32` | `11.87 / 15.93 / 21.82 / 22.20` | **`17.80 / 29.99 / 50.31 / 51.77`** | **`6.38 / 10.33 / 15.25 / 15.60x`** | **`1.50 / 1.88 / 2.31 / 2.33x`** | `4.25 / 5.48 / 6.62 / 6.69x` |
| `9655P` `Qwen2.5-7B` (`7`) | `pp512` *(prefill)* | `[36.08, 36.69]` | `[23.28, 23.33]` | `[35.21, 36.17]` | `0.985x` (ov) | **`1.538x`** | `0.641x` |

**Key reconciliations & takeaways:**
- **Noisy launch 3 on `9655P`:** Launch 3 of `stock_auto` on `EPYC 9655P Llama-3.1-8B` ran slower across every metric (`tg64 4.33` vs `5.17 / 5.23 tok/s`, `pp512 25.05` vs `28.87 / 28.75`, non-test wall time `700.6 s` vs `661.3 / 658.1 s`; `9655P Qwen2.5-7B` launch 3 also showed higher non-test wall time `581.2 s` vs `522.0 / 526.2 s`). Intervals remain non-overlapping across all 32 cells; excluding launch 3 (rounds 1–2 only) adjusts `9655P Llama` mean ratios to **`1.37x` (`tg64`), `8.2x` (`pp5`), `14.57x` (`pp63`), and `0.995x` (`pp512`)**.
- **Peak memory and `pp512` overhead of `-fa 0` (`os.wait4` kernel `ru_maxrss`):** At `32K`, disabling FlashAttention (`-fa 0`) adds **`+1.99 GiB`** peak RAM on `Llama-3.1-8B` (`17.98` vs `15.99 GiB`) and **`+1.70 GiB`** on `Qwen2.5-7B` (`12.73` vs `11.03 GiB` on `4564P`; `12.73` vs `11.02 GiB` on `9655P`), and lowers `pp512` throughput by **`20.6%–21.9%`** on `4564P` and **`33.4%–35.9%`** on `9655P` (`+25.9%–56.1%` longer wall time; `6.6%–8.9%` lower throughput even at `d = 0`). Compared to `stock_auto`, `v2_auto` adds `<= 1.0 MiB` peak RSS on `4564P` and up to `+3.28 MiB` across launches on `9655P`.
- **`R = 5 * tg64 / pp5` collapse fixed:** Drops from **`6.89 -> 1.20`** (`4564P Llama`), **`8.08 -> 1.38`** (`4564P Qwen`), **`9.91 -> 1.65`** (`9655P Llama`), and **`9.77 -> 1.88`** (`9655P Qwen`).
- **Additional `Llama-3.2-1B` (`G = 4, D = 64`, `-fa 1`, earlier 2-file build on `7bc9394`):** `32K` `tg64 1.516x` / `pp5 5.999x` (`4564P`); `tg64 1.154x` / `pp5 9.716x` (`9655P`; `1.623x / 15.09x` at `64K` on the earlier AVX-512 prototype).

### 5.2. Non-GQA MHA (`Qwen1.5-1.8B-Chat`, `G = 1`) and `t = 16` (`8 Cores x 2 SMT`) Batch Sweep (Single Launch, `v2`)

- **Non-GQA MHA (`H_q = H_kv = 16`, single launch, `-r 2`):** Because `MHA n = 1` stays on `one_chunk`, `tg64` remains near parity (`0.995x–1.090x`, with three single-launch dips: `0.944x` at `4564P d=8192`, `0.963x` at `9655P d=0`, and `0.965x` at `9655P d=32768` with repeat overlap), while batched `pp2 / pp3 / pp5` gain on every depth `>= 2048`: **`1.20x–1.39x`** (`2K`), **`1.54x–2.20x`** (`8K`), **`1.79x–4.55x`** (`32K`) on `4564P`, and **`1.38x–1.51x`** (`2K`), **`1.68x–2.72x`** (`8K`), **`1.41x–3.79x`** (`32K`) on `9655P`.
- **Batch sweep (`Llama-3.1-8B`, `d = 2048` & `32768`, `t = 8` & `16` threads on 8 physical cores, single launch):** `40 / 40` cells exceed `1.0x`:
  - `d = 2048` (`tg64`, `4` cells): **`1.02x–1.07x`**;
  - `d = 2048` (`pp2..pp63`, `24` cells): **`1.15x–1.68x`** (`1.15x–1.36x` at `4564P t=16`, peak RSS delta `-4.85 to +5.71 MiB` across all `2K` cells);
  - `d = 32768, t = 16` (`pp2..pp63`, `12` cells): **`3.09x–12.27x`** (`4564P`) and **`4.25x–12.89x`** (`9655P`), with peak RSS delta **`+0.01 to +1.93 MiB`** relative to `stock_auto`.

### 5.3. Pure Non-AVX-512 Build (`AVX2 + FMA + F16C`, Verified `zmm = 0`, Earlier 2-File Build on `7bc9394`)

Throughput below was measured on the earlier 2-file build on `7bc9394` with `-DGGML_AVX512=OFF` (`objdump -d` confirms `zmm = 0`, `t = 8, -fa 1, r = 2`, archived externally); final-patch verification (`7bc9394` and `571cefa`) confirmed `test-backend-ops` correctness, `flash_attn_ext_tiled` parity, and `zmm = 0` without re-benchmarking AVX2 speed:

| CPU | Model (`G`) | Depth `d` | `tg64` Stock -> Patched (`Ratio`) | `pp5` Stock -> Patched (`Ratio`) | $R_{\text{stock}} \to R_{\text{patched}}$ |
| :--- | :--- | ---: | :---: | :---: | :-: |
| `EPYC 4564P` (2-ch) | `Llama-3.1-8B` (`4`) | `0 / 8192 / 32768` | `1.002x / 1.078x` / **`1.408x`** (`2.59->3.65`) | `0.998x / 1.923x` / **`9.045x`** (`1.58->14.25`) | `8.22 -> 1.28` (`32K`) |
| `EPYC 9655P` (12-ch) | `Llama-3.1-8B` (`4`) | `0 / 8192 / 32768` | `1.001x / 1.158x` / **`0.974x`** (`6.60->6.43`) | `1.008x / 2.299x` / **`6.006x`** (`2.82->16.91`) | `11.72 -> 1.90` (`32K`) |
| `EPYC 9655P` (12-ch) | `Qwen2.5-7B` (`7`) | `32768` | **`1.440x`** (`7.19->10.36`) | **`7.258x`** (`2.91->21.13`) | `12.35 -> 2.45` |

*Empirical note:* On 12-channel `EPYC 9655P`, pure AVX2 loses `24%–31%` relative to native AVX-512 uniformly across `M = 4, 7, 20, 35`, leaving `Llama tg64` at `0.974x` (`6.43` vs `6.60 tok/s`). The exact AVX2 bottleneck on high-bandwidth servers remains unisolated and is reported explicitly as an empirical limitation.

### 5.4. Thread Scaling (`t = 4, 8, 16`, `Llama-3.1-8B`, `-fa 1`, Earlier 2-File Build on `7bc9394`)

- **`EPYC 4565P` (2-ch Zen 5, `t = 4 / 8 / 16` on 8 cores, `d = 32768`):** `tg64` **`1.644x / 1.209x / 1.113x`** (`1.90->3.12`, `3.09->3.73`, `3.40->3.78`); `pp5` **`7.195x / 5.513x / 4.540x`** (`R: 5.77..4.50 -> 1.32..1.10`); at `d = 0`: `0.985x–1.002x`.
- **`EPYC 9654` (12-ch Zen 4, `d = 32768, t = 4`):** `tg64` **`1.987x`** (`1.32->2.63`), `pp5` **`8.350x`** (`0.78->6.53`, `R: 8.45 -> 2.01`); at `d = 0` (`t = 4 / 8 / 16`): `0.976x–1.043x`.

### 5.5. Full-Logit Speculative Verification (`V_N`) vs. Last-Logit-Only (`llama-bench ppN`, `v2` on `7bc9394`)

Separate from the 3-launch `llama-bench` suite, [`../scripts/bitwise_probe.cpp`](../scripts/bitwise_probe.cpp) directly timed full-logit verification (`batch.logits[0..N-1] = 1`) alongside last-logit-only batches at `pos = 32000` (`Llama-3.1-8B`, `EPYC 9655P`, `t = 8`, `REPACK=OFF`, 1 warmup + 3 consecutive reps per build; raw data in [`../results/epyc_9655p_3launch_matrix.json`](../results/epyc_9655p_3launch_matrix.json)):

| `N` | `all_logits` (`V_N`): `stock` -> `v2` | `v2` Verification Speedup (`all_logits`) | `V_N / V_1` (`stock -> v2`) | `all_logits` vs `last_logit_only` on `v2` |
| :-: | :---: | :-: | :-: | :-: |
| `1` | `193.33 -> 139.23 ms` (`7.18 tok/s`) | **`1.389x`** | `1.000 -> 1.000` | — |
| `3` | `1,088.08 -> 198.66 ms` (`15.10 tok/s`) | **`5.477x`** | `5.628 -> 1.427` | `-0.08%` (`198.66` vs `198.82 ms`) |
| `4` | `1,421.36 -> 226.08 ms` (`17.69 tok/s`) | **`6.287x`** | `7.352 -> 1.624` | — |
| **`5`** | **`1,766.44 -> 251.88 ms`** (`19.85 tok/s`) | **`7.013x`** | **`9.137 -> 1.809`** | **`+2.19%`** (`251.88` vs `246.47 ms`) |
| `8` | `2,787.19 -> 325.15 ms` (`24.60 tok/s`) | **`8.572x`** | `14.417 -> 2.335` | **`+2.83%`** (`325.15` vs `316.20 ms`) |

At `32K`, evaluating all `N` logits adds only **`+2.19%` (`N = 5`) to `+2.83%` (`N = 8`)**, confirming that `pp5` verification-step speedups (`7.15x` last-only vs **`7.013x`** full-logit) carry directly into the speculative verification step (this measures the verification step itself, not full end-to-end speculative generation including drafting).

---

## 6. Consequences for End-to-End Speculative Decoding *(Earlier AVX-512 Prototype — Harness Not Included)*

*Provenance notice: The end-to-end speculative decoding results in this section were measured with an earlier AVX-512 grouped-attention prototype on `llama.cpp` `483cab3dd913` and an external speculative-decoding harness that is not included in this repository. They are retained as motivation showing why fixing the `pp5` verification bottleneck matters for long-context CPU speculative decoding.*

Once verification cost drops from `R = 6.89–9.91` to `R = 1.20–1.88`, long-context CPU speculative decoding becomes viable again (`Llama-3.1-8B-Instruct` + `Llama-3.2-1B-Instruct`, `Q4_K_M`, FP16 KV, `k = 4`, greedy, `96` tokens/arm):

1. **Multi-document evaluation (`EPYC 4565P`, 32K, 6 documents):** Baseline single-pass autoregressive decoding reaches `4.47 tok/s` (`1.39x` stock `3.21`). Stock row-by-row verification collapses speculative decoding to `2.06 tok/s` (`0.46x` equal-footing, `0.65x` stock); tiled `Q_TILE = 5` reaches `3.47 tok/s` (`0.78x`); grouped verification lifts published open draft selectors to **`8.49 tok/s` (`1.90x [1.38, 2.42]`, `Streaming-1024`)**, **`9.00 tok/s` (`2.01x [1.42, 2.60]`, `Quest`)**, and **`9.24 tok/s` (`2.07x [1.39, 2.74]`, `RaBitQ`)**.
2. **Equal-footing full-KV draft control (`EPYC 4564P`, bit-identical `96/96` text):** Applying grouped attention to the 1B draft cuts full-KV draft latency by `35%–50%` (`639->346 ms`, `685->386 ms`, `938->467 ms`), yielding fair sparse-draft gains over a full-KV grouped draft of **`+14% to +25%`** (32K summary document, `REPACK=OFF`: `Quest 3.55` vs `2.85 tok/s`), **`+30% to +47%`** (32K code document, `REPACK=OFF`: `Streaming-1024 6.41` vs `4.38 tok/s`), and **`+50% to +65%`** (64K RAG-QA document, `REPACK=ON`: `Quest 6.86`, `RaBitQ 7.30` vs `4.57 tok/s`).

---

## 7. Quality (`llama-perplexity`), Bitwise Invariance, and the Speed Price of `REPACK=OFF` (`v2` on `7bc9394`)

Using [`../scripts/bitwise_probe.cpp`](../scripts/bitwise_probe.cpp) (`pos = 32000, 32029, 32253`, internal `cb_eval` float nodes compared on slot `0`, logits compared across all `5` slots `0..4`, `128,256` logits) and `llama-perplexity` characterizes numerical behavior on CPU:

| Build & Condition | Slot-0 Float `cb_eval` Entries Exact (excl. `GET_ROWS`) | First Divergent Entry (Slot 0, excl. `GET_ROWS`) | All-Slot (`0..4`) Logit Max Diff | Bitwise Equal Logit Slots |
| :--- | :-: | :--- | :---: | :-: |
| `REPACK=ON` (`grouped` or `stock`, earlier probe) | `6 / 552` | `Qcur-0` (`MUL_MAT`, `1.9e-6–2.4e-6`) | `0.350–0.579` (slot 0) | `0` (causes greedy forks at margins `< 0.05`) |
| **`REPACK=OFF` `v2`, intra-256-block (`pos=32000, 32029`, `nek1=32256`)** | **`552 / 552`** *(552/553 matched incl. `GET_ROWS`)* | **None (`0.0`)** | **`0.000e+00` on all 5 slots** | **`10 / 10`** (`100%`) |
| **`REPACK=OFF` `v2`, cross-256-boundary (`pos=32253`, `nek1=32256->32512`)** | `10 / 552` *(10/553 incl. `GET_ROWS`)* | **`node_24: FLASH_ATTN_EXT`** (`3.73e-8` max; first diff `3.50e-10`, `3` ULP) | `0.310–0.431` (`argmax` `5/5`) | `0 / 5` |
| `REPACK=OFF` `stock` (`pos=32000, 32029, 32253`) | `10 / 552` *(10/553 incl. `GET_ROWS`)* | `node_24: FLASH_ATTN_EXT` (`1.14e-6–2.66e-6`) | `0.301–0.502` (`argmax` `15/15`) | `0 / 15` |

- **Two distinct mechanisms:** (1) Under default `REPACK=ON`, `ggml-cpu/arch/x86/repack.cpp` switches from `gemv` (`N <= 3`) to 4-row `gemm` (`N >= 4`), creating `~2e-6` drift at Layer 0 `Qcur-0`; (2) Under `REPACK=OFF`, the grouped split-KV path eliminates `stock`'s everywhere `FLASH_ATTN_EXT` divergence (`1.14e-6–2.66e-6`, caused by `n=1` using 8-chunk split-KV while `n=5` uses 1-chunk `one_chunk`), achieving **exact `0.0` bitwise equivalence on all `10/10` logit sets at the two intra-block starting positions (`pos = 32000, 32029`)** (analytically, `252 / 256 = 98.4%` of uniformly distributed 5-token starting offsets stay within a single 256-token KV alignment block). Across a 256-token boundary (`src/llama-kv-cache.cpp` `get_n_kv` aligns KV length to `256`, shifting 8-thread chunk size `4032 -> 4064`), FP32 summation order shifts Layer-0 `FLASH_ATTN_EXT` by `3.73e-8` max abs diff across `4,096` elements (first differing element: `3.50e-10`, `3` FP32 ULP; logits `0.31–0.43`, `argmax` `5/5` unchanged).
- **Direct `v2` vs. `stock` accuracy (`pos = 32000`, `128,256` logits, `REPACK=OFF`, [`../results/epyc_9655p_direct_logit_diff.json`](../results/epyc_9655p_direct_logit_diff.json)):** `n = 1` `max_abs_diff = 0.3183`, `mean = 0.0544`, `RMSE = 0.0686`, `argmax_equal = True` (`n = 5 s0`: `0.3305 / 0.0558 / 0.0706`, `argmax_equal = True`)—same magnitude as `stock`'s own `n=1` vs `n=5` self-drift (`0.3835`).
- **Paired official WikiText-2 `llama-perplexity` (`EPYC 9654`, `-t 8 -fa on`, `wikitext-2-raw/wiki.test.raw`, [`../results/epyc_9654_wikitext2_perplexity.json`](../results/epyc_9654_wikitext2_perplexity.json)):** Because `llama-perplexity` scores the second half (`pos 1024..2047`) of each `n_ctx = 2048` chunk, setting `-b 32 -ub 32` and `-b 5 -ub 5` satisfies the `ggml_compute_forward_flash_attn_ext_grouped_chunk` dispatch condition (`nek1 >= 1024 >= 512`, `neq1 in {5, 32} < 64`, plus one final 3-token batch per chunk at `-b 5` because `2048 = 409 * 5 + 3`) on all scored tokens (inferred from dispatch conditions; runtime kernel trace was not logged):

| Model (`Q4_K_M`) | Config (`-c 2048 -fa on`) | Scored Tokens | `stock_native` PPL (`wall`) | `v2` PPL (`wall`) | `ΔPPL` (`rel %`) | Wall Speedup |
| :--- | :--- | ---: | :---: | :---: | :---: | :-: |
| `Llama-3.1-8B-Instruct` | `-b 32 -ub 32 --chunks 8` | `8,184` | `5.8777 +/- 0.1513` (`346.59 s`) | **`5.8833 +/- 0.1515`** (`274.26 s`) | `+0.0056` (`+0.095%`) | **`1.264x`** |
| `Qwen2.5-7B-Instruct` | `-b 32 -ub 32 --chunks 8` | `8,184` | `5.4198 +/- 0.1417` (`317.96 s`) | **`5.4125 +/- 0.1414`** (`249.34 s`) | `-0.0073` (`-0.135%`) | **`1.275x`** |
| `Llama-3.1-8B-Instruct` | `-b 5 -ub 5 --chunks 2` | `2,046` | `8.1308 +/- 0.4396` (`141.36 s`) | **`8.1103 +/- 0.4380`** (`119.22 s`) | `-0.0205` (`-0.252%`) | **`1.186x`** |

  Under paired chunk-by-chunk comparison (two-sided paired t-test, `df = 7`, `+/-` denotes SE of the 8 paired differences; `llama-perplexity` prints cumulative estimates, so the per-chunk difference of mean loss is recovered as `d_i = i * r_i - (i - 1) * r_(i-1)` with `r_i = ln(PPL_v2,i / PPL_stock,i)` and `r_0 = 0`), neither 8-chunk run differs significantly from zero (`Llama b=32`: `+0.095% +/- 0.058%`, `t = +1.65`, `p = 0.14`; `Qwen b=32`: `-0.135% +/- 0.134%`, `t = -1.01`, `p = 0.35`; `Llama b=5`: `-0.43%` and `-0.07%` across 2 chunks, insufficient for SE). Single-run wall speedups (`1.19x–1.28x`, non-interleaved, `EPYC 9654`) are indicative only.
- **Measured throughput cost of `-DGGML_CPU_REPACK=OFF` (`EPYC 4564P`, 32K, earlier prototype):** slows plain decoding by **`10.4%–19.8%`** and speculative arms by **`7.7%–32.2%`**.

---

## 8. Codegen Fix, Prefill Observations, and Remaining Limitations

### 8.1. Diagnosing and Fixing the GCC 14.2 `pp512` Codegen Regression (`flash-attn-grouped.cpp`)

When `ggml_compute_forward_flash_attn_ext_grouped_chunk` resided inside `ops.cpp` (`v2`), 2-channel `EPYC 4564P` showed a non-overlapping **`-2.86%` (`Llama-3.1-8B`) to `-3.88%` (`Qwen2.5-7B`)** slowdown on the untouched `pp512` (`use_tiled`) path at `32K` (`+24.3 s` / `+15.9 s` non-test fill time; on 12-channel `9655P` intervals overlapped at `0.995x` Llama rounds 1–2 and `0.985x` Qwen).

Capturing GCC 14.2 `-fopt-info-inline-all` and `objdump -d` under `znver4` and `znver5` ([`../results/epyc_4564p_gcc_codegen_and_ub_sweep.json`](../results/epyc_4564p_gcc_codegen_and_ub_sweep.json)) isolated the compiler mechanism: adding a second `simd_gemm` call site inside `ops.cpp` caused GCC to keep a shared out-of-line `simd_gemm` body and decline to inline it into `ggml_compute_forward_flash_attn_ext_tiled` (`--param max-inline-insns-auto limit reached`, emitting `2` `simd_gemm` calls vs `0` in `stock`), with `simd_gemm_ukernel<4,4>/<1,4>` then hitting `--param large-stack-frame-growth limit reached`, shrinking `flash_attn_ext_tiled` from `11,905 B (2,279 insns)` to `9,690 B (1,901 insns)`.

Moving `grouped_chunk` to its own translation unit (`ggml/src/ggml-cpu/flash-attn-grouped.cpp`) and deduplicating `ggml_fa_grouped_per_thread_floats` into a single definition ([`grouped-split-kv-7bc939427c7b.diff`](../patch/grouped-split-kv-7bc939427c7b.diff)) was verified on `EPYC 4565P` ([`../results/epyc_4565p_final_patch_verification.json`](../results/epyc_4565p_final_patch_verification.json)):
- **Exact disassembly parity:** `2,279 / 2,279` instructions (`native`) and `2,241 / 2,241` instructions (`pure AVX2`), `0` out-of-line `simd_gemm` calls (`stock == final`).
- **Full correctness:** `6,177 / 6,177` `test-backend-ops` PASS on both `native` (AVX-512) and `pure AVX2` (`zmm = 0`), `0` compiler warnings.
- **Measured `pp512` runtime behavior:** On `EPYC 4564P`, the separate-TU fix recovered `Llama-3.2-1B 32K pp512` from `71.27` (`v2`) to `73.43 tok/s` (`72.57` `stock`, non-overlapping) and `Llama-3.1-8B 32K pp512` from `25.134 s` (`v2`) to `24.442 s` (`24.433 s` `stock`). On `EPYC 4565P` (`Llama-3.2-1B`), the final 7-file patch beat `v2` in clean rounds R0/R1 on all four metrics (`pp5`, `pp512`, `tg64`, `non_test_s`) while measuring `-0.7%` to `-1.4%` below `stock` on `pp512`; round R2 experienced an unattributed transient slowdown around `16:36` UTC (affecting both the tail of `R2 final` and start of `R2 stock`), yielding an overall 3-round `pp512` ratio of `0.9784` and formal verdict `PREFILL_SLOWER` in the archived JSON. Exact machine-code parity in `flash_attn_ext_tiled` is established; residual runtime parity within `1%` on shared hosts remains subject to host noise.

### 8.2. Out-of-PR Observation: Micro-Batched Prefill (`-ub 60/63`) at Long Context

The minimal patch leaves `use_tiled` (`neq1 >= 64`) untouched. Two exploratory follow-ups tested routing prefill through `grouped_chunk` via smaller `-ub`:
- **Fixed 512 tokens at `d = 32768` (`Llama-3.1-8B`, `EPYC 4564P`, [`../results/epyc_4564p_gcc_codegen_and_ub_sweep.json`](../results/epyc_4564p_gcc_codegen_and_ub_sweep.json)):** `-ub 63/60` cut wall time by **`28.6%–30.5%`** (`1.40x–1.44x`) vs `stock -ub 512` (`24.433 s -> 17.112 / 16.988 s`, confirmed in forward and reverse orders; no win at `8K`).
- **Cold-start `32,768` tokens from `d = 0` (`--no-warmup`, `-ub 60` only, `EPYC 4564P`, [`../results/epyc_4564p_cold_32k_prefill_nowarmup.json`](../results/epyc_4564p_cold_32k_prefill_nowarmup.json)):** On `Qwen2.5-7B`, `-ub 60` reduced end-to-end 32K prefill time by **`15.0%`** (`593.0 s` vs `697.5 s`, valid `final@512 / stock@512` control `0.985`, single launch, `0.12–0.15 GiB` lower peak RSS). On `Llama-3.1-8B`, the control run `final@512` suffered a `+21.1%` anomaly (`1,048.63 s` vs `866.1 s` `stock@512`), invalidating the `Llama` cold-prefill comparison (`782.8 s`, formal verdict `WEAK`). Kept strictly outside the upstream patch.

### 8.3. Remaining Limitations & Hardware Coverage

- **Default `llama-server` unified KV cache (`kv_rows != nullptr`):** On `571cefa`, `llama-server` defaults to `n_parallel = -1` (auto), which can select 4 slots and re-enable unified KV even with `-no-kvu` alone, passing a non-null `kv_rows` tensor that bypasses grouped split-KV. For a single-slot CPU server with contiguous KV, pass `llama-server -m model.gguf -ngl 0 -np 1 -no-kvu -fa on` (server throughput has not been measured; activation also requires `neq3 == 1`, `nek1 >= 512`, `neq1 in 1..63`, matching `F16`/`F32` K/V, and GQA for `neq1 == 1`).
- **Untested ISAs & KV types:** Covers contiguous `F16` and `F32` KV caches (`k->type == v->type`, `neq3 == 1`) on x86-64 (AVX-512 & pure AVX2 `zmm = 0`). Quantized KV (`Q8_0`, `Q4_0`), multi-sequence (`neq3 > 1`), ARM64 (Apple Silicon / Graviton / SVE), RISC-V RVV, SpacemiT, clang, MSVC, and ASan/UBSan builds remain unsupported or untested.
- **Activation threshold (`nek1 >= 512`) and `64 MiB` thread-dependent cap:** The patch inherits `nek1 >= 512` from `use_split_kv_path` (not swept across small-core or ARM64 cache hierarchies). The `64 MiB` shared-partials cap (`4 * H_q * N * (DV + 2) * nth <= 67,108,864 B`) causes dispatch to depend on thread count: at `H_q = 64, N = 63, DV = 128`, it falls back to row-by-row execution at `33+` threads (`65+` threads at `H_q = 32, N = 63, DV = 128`).
- **Pure AVX2 on 12-channel servers:** On `EPYC 9655P` under pure AVX2 (`zmm = 0`), `Llama-3.1-8B tg64` at `32K` measured `0.974x`, while `pp5` reached `6.01x` and `Qwen2.5-7B` reached `1.44x tg64 / 7.26x pp5` (earlier 2-file build on `7bc9394`, Section 5.3; AVX2 speed was not re-measured on the final patch).

---

## 9. Related Work & Upstream Context (`#13319`, `#33664`, `#34862`)

| Work / Upstream PR | Setting & Hardware | Context | Relation to Grouped Split-KV (`neq1 = 1..63`) |
| :--- | :--- | :-: | :--- |
| **`llama.cpp` PR `#13319`** (May 2025, open) | Intel i7-10510U (4c), `llama.cpp` CPU | `4.4K` | Pre-dates `use_split_kv_path` and `use_tiled`; grouped `n_gqa` for `n = 1` only (parallelized over `neq1 * H_kv`, re-reading KV `neq1` times for batches). Maintainers requested `llama-bench` and `test-backend-ops` numbers in June 2025. |
| **`llama.cpp` PR `#33664`** (merged Dec 15, 2026) | `llama.cpp` CPU `use_tiled` (`neq1 >= 64`) | Prefill | Adds quantized (`Q8_0`/`Q4_0`) and asymmetric KV support, `+ DK` workspace (`k_tmp`), and explicit `-INFINITY` mask selection to tiled prefill. Our `571cefa` rebase preserves `#33664`'s workspace formula and matches its `-INFINITY` mask selection. |
| **`llama.cpp` RFC `#34862`** (filed Dec 16, 2026) | Xeon 8488C (32t bench) / Apple M4 (tests), `llama.cpp` CPU | `8K–16K` | Complementary two-part proposal: **Part A** adds quantized KV (`Q8_0`/`Q4_0`) and multi-sequence (`neq3 > 1`) support to `use_split_kv_path`; **Part B** proposes an `F16`-only `neq1 == 1` GQA kernel. Our `flash-attn-grouped.cpp` generalizes across both GQA heads and small batches (`neq1 = 1..63`, `F16`/`F32`, `ALiBi`/`softcap`/`bias`/`sinks`) while isolating `ops.cpp` from GCC 14 `pp512` codegen regressions. |
| **Hydragen** (`arXiv:2402.05099`) | A100/H100 GPUs | `<= 16K` | Conceptual GPU ancestor (shared-prefix batched GEMM); none on CPU. |
| **TriForce** (`arXiv:2404.11912`), **MagicDec** (`arXiv:2408.11049`), **LongSpec** (`arXiv:2502.17421`), **Vegas** (`arXiv:2602.07223`), **VeriCache** (`arXiv:2605.17613`) | GPUs (`A100/H100/4090`) | `<= 128K` | GPU hierarchical, self-speculative, or lossy-KV-draft / full-KV-verify long-context serving; none target CPU `FLASH_ATTN_EXT` KV re-reads. |
| **SpecAttn** (`arXiv:2510.27641`) & **Dustin** (`arXiv:2606.24957`) | GPUs (`4090/A100/H100`) | `2K–32K` | Approximate/sparse verification pruning target KV (`+15.29%` PG-19 PPL in SpecAttn); we keep exact lossless target verification. |
| **Lossless but Not Free** (`arXiv:2607.17283`) | Apple M3 Metal, `llama.cpp` | `<= 788` ch | Direct Metal counterpart for short-context weight matmul (`N = 2..7`, `~0.1` logit drift); our work exposes the long-context CPU KV-attention counterpart (`GGML_FA_TILE_Q = 64`) with a 552-node `cb_eval` proof. |
| **SubTernary** (`arXiv:2610.28671`) | Xeon Gold 5218 (AVX2), `llama.cpp` | `128–8192` | Orthogonal (unified graph execution and transactional KV rollback); leaves CPU `FLASH_ATTN_EXT` untouched. The paper attributes its observed `llama.cpp` SD slowdown at `L = 8192` (`0.295` vs `0.556 tok/s`) to graph-switching and KV-rollback overhead; whether upstream redundant KV reads in `FLASH_ATTN_EXT` also contribute on that setup is a plausible hypothesis that remains directly untested. |

---

## 10. Reproducibility

The patches, the build-and-verification script, the probe, the figure-generation code, and the primary `v2` / `7bc9394` / `571cefa` JSON logs behind Sections 4, 5.1, 5.2, 5.5, 7, and 8 are included in this repository:
- Patches: [`../patch/grouped-split-kv-master-571cefa.diff`](../patch/grouped-split-kv-master-571cefa.diff) (`571cefad8a0a`), [`../patch/grouped-split-kv-7bc939427c7b.diff`](../patch/grouped-split-kv-7bc939427c7b.diff) (7-file `7bc9394`), and [`../patch/grouped_single_tu_v2.diff`](../patch/grouped_single_tu_v2.diff) (historical 5-file `v2` on `7bc9394`).
- Scripts: [`../scripts/reproduce.sh`](../scripts/reproduce.sh), [`../scripts/bitwise_probe.cpp`](../scripts/bitwise_probe.cpp), and [`../scripts/plot_figures.py`](../scripts/plot_figures.py).
- Primary results & checksums: [`../results/`](../results/) and [`../results/SHA256SUMS.txt`](../results/SHA256SUMS.txt).

Not bundled: the benchmark drivers that produced the archived JSON logs (`reproduce.sh --mode full` reruns the Section 5.1 three-launch protocol and the Section 7 perplexity pairs on one model); the source of the standalone masked-`NaN` CPU check and the one-line `VKQ32` mutation of Section 4, which `reproduce.sh` does not run (both are archived checks whose outputs are kept as raw log excerpts in [`../results/ryzen_ai9_365_571cefa_verification.json`](../results/ryzen_ai9_365_571cefa_verification.json)); the intermediate separate-TU `fix` patch of Section 8.1; and the harnesses behind Sections 5.3, 5.4, 6, and the Section 3 layer breakdown, which summarize earlier prototype/build runs.

---

## References

- `llama.cpp` PR `#13319` (`ZelinMa557`, May 2025): https://github.com/ggml-org/llama.cpp/pull/13319
- `llama.cpp` PR `#33664` (merged Dec 2026): https://github.com/ggml-org/llama.cpp/pull/33664
- `llama.cpp` RFC `#34862` (Dec 2026): https://github.com/ggml-org/llama.cpp/issues/34862
- Juravsky et al. (2024). *Hydragen: High-Throughput LLM Inference with Shared Prefixes.* https://arxiv.org/abs/2402.05099
- Sun et al. (2024). *TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding.* COLM 2024. https://arxiv.org/abs/2404.11912
- Sadhukhan et al. (2025). *MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding.* ICLR 2025. https://arxiv.org/abs/2408.11049
- Yang et al. (2025). *LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification.* https://arxiv.org/abs/2502.17421
- Shah (2025). *SpecAttn: Speculating Sparse Attention.* https://arxiv.org/abs/2510.27641
- Yue, Xue, & Huang (2026). *Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention.* https://arxiv.org/abs/2602.07223
- Yao et al. (2026). *VeriCache: Turning Lossy KV Cache into Lossless LLM Inference.* https://arxiv.org/abs/2605.17613
- Lee et al. (2026). *Dustin: Draft-Augmented Sparse Verification for Efficient Long-Context Generation with Speculative Decoding.* https://arxiv.org/abs/2606.24957
- Chordiya (2026). *Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware.* https://arxiv.org/abs/2607.17283
- Yuan (2026). *Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation.* https://arxiv.org/abs/2610.28671
