# Faster CPU Inference for llama.cpp — Grouped Split-KV Flash Attention

Speed up long-context CPU decoding and small-batch / speculative verification in `llama.cpp` without changing model formats or weights — using a portable, zero-intrinsics grouped split-KV patch for `FLASH_ATTN_EXT`.

> **Important `llama-server` scope note:** The `tg64` and `ppN` throughput figures below come from **`llama-bench`**; the `V_5` row uses a separate full-logit probe ([`scripts/bitwise_probe.cpp`](scripts/bitwise_probe.cpp)). Server throughput has not been measured. On `571cefa`, `llama-server` defaults to `n_parallel = -1` (auto), which can select 4 slots and re-enable a unified KV cache (`kv_rows != nullptr`, `tools/server/server.cpp`) even when `-no-kvu` is passed alone. Neither upstream `use_split_kv_path` nor this grouped path activates when `kv_rows != nullptr`. For a single-slot CPU server with contiguous KV, pass **`llama-server -m model.gguf -ngl 0 -np 1 -no-kvu -fa on`** (activation also requires eligible shapes/types: `neq3 == 1`, `nek1 >= 512`, `neq1 in 1..63`, matching `F16` or `F32` K/V, and GQA for `neq1 == 1`).
>
> **Upstream base:** `ggml-org/llama.cpp` `master` commit `571cefad8a0a65ffe1301f55d919b841d0da36bb` (preserving PR [`#33664`](https://github.com/ggml-org/llama.cpp/pull/33664) workspace sizing and `-inf` mask selection). Archived benchmark baseline: `7bc939427c7bb76d770e90d944790db5bc3eabfd`. Related discussions: [`#13319`](https://github.com/ggml-org/llama.cpp/pull/13319), [`#34862`](https://github.com/ggml-org/llama.cpp/issues/34862).
>
> **Code:** branch [`feat/cpu-fa-grouped-split-kv`](https://github.com/aim-do/llama.cpp/tree/feat/cpu-fa-grouped-split-kv) of the fork [`aim-do/llama.cpp`](https://github.com/aim-do/llama.cpp), one commit on top of `571cefa`. The default branch of the fork is unmodified upstream `master`, so clone the branch explicitly: `git clone -b feat/cpu-fa-grouped-split-kv https://github.com/aim-do/llama.cpp`. The same change as a patch file: [`patch/grouped-split-kv-master-571cefa.diff`](patch/grouped-split-kv-master-571cefa.diff).

---

## Summary of Measured Results

*Conditions: measured on the historical single-TU `v2` patch ([`patch/grouped_single_tu_v2.diff`](patch/grouped_single_tu_v2.diff) on `7bc939427c7b`), `32K` context, `t = 8` pinned threads, `Q4_K_M`, contiguous `F16` KV cache, AVX-512 builds on `AMD EPYC 4564P` (2-ch) & `AMD EPYC 9655P` (12-ch). The rebased 7-file patch on `571cefad8a0a` isolates `flash-attn-grouped.cpp` in its own translation unit and has a saved verification summary with raw log excerpts ([`results/ryzen_ai9_365_571cefa_verification.json`](results/ryzen_ai9_365_571cefa_verification.json): `test-backend-ops`, disassembly parity, mutation dispatch, and standalone CPU mixed-tile masked-`NaN` check), without a new `llama-bench` speed matrix.*

| Scenario | Measured Result (`v2` on `7bc9394`, `32K`, `t = 8`, `F16` KV) |
| :--- | :--- |
| **Plain 1-token decoding (`tg64`)** | **`1.33x – 1.99x`** vs default `-fa auto` (`1.03x – 1.35x` vs `-fa 0`) |
| **Small 5-token batch (`pp5`)** | **`7.69x – 10.33x`** vs default `-fa auto` (`1.51x – 1.88x` vs `-fa 0`) |
| **Batch up to 63 tokens (`pp63`)** | **`13.45x – 15.60x`** vs default `-fa auto` (`1.80x – 2.35x` vs `-fa 0`) |
| **Full-logit verify step (`V_5`, all 5 logits)** | **`7.01x`** verification-step speedup (`1,766.44 -> 251.88 ms`, standalone `REPACK=OFF` probe on `Llama-3.1-8B`, `EPYC 9655P`, `pos = 32000`; verification step only, not full generation) |
| **Peak RAM vs disabling FA (`-fa 0`)** | Keeps FlashAttention active, avoiding `-fa 0`'s **`+1.70 to +1.99 GiB`** extra peak RSS and `20.6%–35.9%` `pp512` slowdown |
| **Model format / retraining** | **None required** (drop-in GGUF compatibility, `F16` and `F32` KV caches) |
| **Perplexity (WikiText-2, `-c 2048 -fa on`)** | No statistically significant shift on two 8-chunk `b = 32` evaluations (`Llama`: `+0.095% +/- 0.058%`; `Qwen`: `-0.135% +/- 0.134%`); `Llama b = 5` tested on 2 chunks (`-0.252%`) |

![Speedup vs. Batch Size at 32K Context (Single-TU v2 on 7bc9394)](figures/speedup_vs_batch_size.png)

![Context-Length Scaling on Non-GQA MHA and GQA (Single-TU v2 on 7bc9394)](figures/speedup_vs_context_length.png)

---

## Why It Works

In `llama.cpp` on CPU (`ggml/src/ggml-cpu/ops.cpp`), default FlashAttention (`-fa auto` on contiguous KV) re-reads each KV head repeatedly:
- For **single-token decode (`neq1 = 1`)**, `use_split_kv_path` loops over query heads independently, reading each KV head **$G$ times** (`4x` on `Llama-3.1-8B`, `7x` on `Qwen2.5-7B`).
- For **small batches (`neq1 in 2..63`, below `GGML_FA_TILE_Q = 64`)**, dispatch falls through to a row-by-row loop reading each KV head **$G \cdot N$ times** (`20x` at `N = 5` on `Llama-3.1-8B`, `35x` on `Qwen2.5-7B`, `252x` / `441x` at `N = 63`).

This patch generalizes `use_split_kv_path` to `neq1 in 1..63` inside a dedicated translation unit (`ggml/src/ggml-cpu/flash-attn-grouped.cpp`). For each KV head, the kernel streams each thread's KV slice **once per tile of up to `Q_TILE_SZ = 64` grouped queries**, cutting full-mask logical KV passes from $G \cdot N$ to $P = \lceil G \cdot N / 64 \rceil$ — up to a **`64x` logical KV pass reduction** (e.g. `G = 4, N = 16`; `1` pass whenever $G \cdot N \le 64$, such as `N = 1` and `N = 5` on `Llama-3.1-8B` / `Qwen2.5-7B`; `4` and `7` passes at `N = 63` instead of `252` and `441`, a `63x` logical pass reduction; this measures logical KV passes, not application speedup) — using existing `simd_gemm` and `ggml_vec_*` with zero ISA-specific intrinsics.

Isolating the grouped kernel in its own translation unit resolves a GCC 14.2 inlining-budget regression in `ops.cpp` (`-2.86%` to `-3.88%` on `4564P` `pp512` under single-TU `v2`), restoring exact `flash_attn_ext_tiled` disassembly parity (`2,279 / 2,279` native and `2,241 / 2,241` pure AVX2 on `7bc9394`; `0` out-of-line `simd_gemm` calls on both `7bc9394` and `571cefa`). *Caveat:* in the archived 3-round `Llama-3.2-1B` control on `EPYC 4565P` (`results/epyc_4565p_final_patch_verification.json`), one round experienced a transient slowdown, giving an aggregate `pp512` ratio of `0.9784` (`PREFILL_SLOWER`, `-0.7%` to `-1.4%` in the two clean rounds).

---

## Detailed Headline Table (`v2` on `7bc9394`, `32K`, `t = 8`, 3 Interleaved Launches)

| CPU & Model (`G`) | `tg64` vs `-fa auto` | `tg64` vs `-fa 0` | `pp5` vs `-fa auto` | `pp63` vs `-fa auto` | `pp2..pp63` vs `-fa 0` | Peak RSS avoided vs `-fa 0` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Consumer `EPYC 4564P`** (2-ch) — `Llama-3.1-8B` (`4`) | **`1.333x`** | **`1.030x`** | **`7.69x`** | **`14.63x`** | `1.21x–1.84x` | **`1.99 GiB`** |
| **Consumer `EPYC 4564P`** (2-ch) — `Qwen2.5-7B` (`7`) | **`1.441x`** | **`1.185x`** | **`8.46x`** | **`13.45x`** | `1.30x–1.81x` | **`1.70 GiB`** |
| **Server `EPYC 9655P`** (12-ch) — `Llama-3.1-8B` (`4`) | **`1.450x`** *(1.37x)* | **`1.133x`** | **`8.73x`** *(8.2x)* | **`15.58x`** *(14.57x)* | `1.28x–2.35x` | **`1.99 GiB`** |
| **Server `EPYC 9655P`** (12-ch) — `Qwen2.5-7B` (`7`) | **`1.986x`** | **`1.353x`** | **`10.33x`** | **`15.60x`** | `1.50x–2.33x` | **`1.70 GiB`** |

*Note: Parenthetical ratios for `9655P Llama-3.1-8B` exclude noisy launch 3 of `stock_auto` (rounds 1–2 only). Full tables, single-launch MHA & `t = 16` sweeps, pure AVX2 caveats, and exact variant provenance are in [`report/technical-report.md`](report/technical-report.md).*

### Correctness & Numerical Verification

- **Rebased 7-file patch on `571cefad8a0a` (`verified_commit 3dcb0bf`, `HEAD^{tree} e2f7c3c7`, `patch sha256 9ce2e5f6`):** End-to-end `reproduce.sh --mode quick` run (`0` warnings, `zmm = 0`, exact `2,711 / 2,711` normalized mnemonic parity and `0` `simd_gemm` calls in `flash_attn_ext_tiled`), **`6,282 / 6,282` PASS** on native AVX-512 (`TEST_ARG_HARDWARE_CONCURRENCY=6, 16, 18`) and pure AVX2 (`TEST_ARG_HARDWARE_CONCURRENCY=16`), a `+1.0f` `VKQ32` mutation check failing **`1,601 / 6,282`** cases while proving exact `64 MiB` boundary dispatch (`nh = 32` `FAIL` vs `nh = 33` `OK` at 8 threads), and a standalone CPU-only mixed-tile masked-`NaN` K check (`masked_from = 257`, `kv = 512`, `nb = 5`, `8` threads: `nan_grp = 0, max_diff = 0.000e+00` with `-INFINITY` select vs `nan_grp = 5,120` when reverted to `ggml_vec_add_f32`) — saved with raw log excerpts in [`results/ryzen_ai9_365_571cefa_verification.json`](results/ryzen_ai9_365_571cefa_verification.json).
- **Archived 7-file patch on `7bc939427c7b`:** `6,177 / 6,177` PASS on native AVX-512 and pure AVX2 (`zmm = 0`), `0` warnings, exact `2,279 / 2,279` & `2,241 / 2,241` `flash_attn_ext_tiled` instruction parity ([`results/epyc_4565p_final_patch_verification.json`](results/epyc_4565p_final_patch_verification.json)).
- **Bitwise invariance (`v2`, `REPACK=OFF`, `cb_eval`):** At intra-block starts (`pos = 32000, 32029`), `10 / 10` batch logit slots (`0..4`) matched with `0.000e+00` diff and `552 / 553` matched slot-0 `cb_eval` callback entries (`552 / 552` after excluding `node_1`, a `GET_ROWS` entry; internal nodes compared on slot 0 only, logits on all 5 slots); at cross-256-boundary start `pos = 32253`, `0 / 5` slots were bitwise equal (`argmax 5/5`, Layer-0 `FLASH_ATTN_EXT` max diff `3.73e-8` across 4,096 elements; first differing element `3.50e-10`, `3` FP32 ULP). Analytically, `252 / 256` (`98.4%`) of uniform 5-token starts do not cross a 256-token KV alignment boundary.

---

## Quickstart & Reproduction

[`scripts/reproduce.sh`](scripts/reproduce.sh) supports two explicit modes (use separate `--workdir` directories so the overwrite guard protects previous trees, or pass `--force`):

1. **`--mode quick` (default):** clones `ggml-org/llama.cpp`, applies the patch cleanly, builds `stock` (native), `patched` (native & pure AVX2 `no-AVX-512`), compiles and launch-checks [`scripts/bitwise_probe.cpp`](scripts/bitwise_probe.cpp), verifies `0` touched-file warnings, strictly verifies `zmm = 0` and `flash_attn_ext_tiled` mnemonic parity, runs `test-backend-ops` with explicit `TEST_ARG_HARDWARE_CONCURRENCY=16` (`8` backend threads) on native & pure AVX2, and emits an isolated per-run `repro_quick_summary.json`:

```bash
./scripts/reproduce.sh --mode quick \
  --workdir /tmp/llama-grouped-quick \
  --commit 571cefad8a0a65ffe1301f55d919b841d0da36bb
```

2. **`--mode full`:** runs everything in `quick`, plus builds `stock` (pure AVX2 `zmm = 0` + AVX2 parity) and `REPACK=OFF` (`stock` & `patched` + `bitwise_probe`), and—when `MODEL_GGUF` (and optionally `WIKITEXT_FILE`, `--cpu-list`) are set—runs 3 interleaved cyclic `llama-bench` launches (`-r 2`), pure-AVX2 speed comparison, numerical `bitwise_probe` (`REPACK=OFF`), paired WikiText-2 `llama-perplexity` (a log without a final PPL estimate is an error; fewer chunks than requested is reported as incomplete), and saves an isolated `repro_full_results.json`:

```bash
MODEL_GGUF=/path/to/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
WIKITEXT_FILE=/path/to/wiki.test.raw \
./scripts/reproduce.sh --mode full \
  --workdir /tmp/llama-grouped-full \
  --commit 571cefad8a0a65ffe1301f55d919b841d0da36bb \
  --threads 8 --cpu-list 0-7
```

3. **Reproducing the historical single-TU `v2` patch (`7bc9394`):** pass `--variant v2` (automatically selects `7bc939427c7bb76d770e90d944790db5bc3eabfd`, [`patch/grouped_single_tu_v2.diff`](patch/grouped_single_tu_v2.diff), and diagnostic-only disassembly diff):

```bash
./scripts/reproduce.sh --mode quick --variant v2 --workdir /tmp/llama-grouped-v2
```

To regenerate deterministic PNG and LF-normalized SVG figures from `results/*.json`:

```bash
python3 scripts/plot_figures.py
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`patch/grouped-split-kv-master-571cefa.diff`](patch/grouped-split-kv-master-571cefa.diff) | Clean 7-file patch rebased onto `571cefad8a0a65ffe1301f55d919b841d0da36bb` (with `#33664` workspace + `-inf` masking). |
| [`patch/grouped-split-kv-7bc939427c7b.diff`](patch/grouped-split-kv-7bc939427c7b.diff) | Frozen 7-file separate-TU patch verified on `7bc939427c7bb76d770e90d944790db5bc3eabfd`. |
| [`patch/grouped_single_tu_v2.diff`](patch/grouped_single_tu_v2.diff) | Historical 5-file single-TU `v2` patch on `7bc939427c7bb76d770e90d944790db5bc3eabfd` (source of the 32K 3-launch matrix). |
| [`report/technical-report.md`](report/technical-report.md) | Full technical report: provenance map, diagnosis, patch design, all tables, codegen analysis, and caveats. |
| [`figures/`](figures/) | Deterministic PNG & LF SVG figures (`speedup_vs_batch_size`, `speedup_vs_context_length`). |
| [`scripts/reproduce.sh`](scripts/reproduce.sh) | Two-mode (`quick` / `full`) + `--variant final|v2` build, `zmm=0`, mnemonic parity, `test-backend-ops`, and benchmark harness. |
| [`scripts/bitwise_probe.cpp`](scripts/bitwise_probe.cpp) | Standalone `cb_eval` bitwise invariance (`n=1` vs `n=5`) and full-logit `V_1/3/4/5/8` timing probe. |
| [`scripts/plot_figures.py`](scripts/plot_figures.py) | Deterministically regenerates both PNG and SVG figures directly from `results/*.json`. |
| [`results/`](results/) | 8 JSON result/verification files (`epyc_*`, `ryzen_ai9_365_571cefa_verification.json`) + [`SHA256SUMS.txt`](results/SHA256SUMS.txt). |

---

## Scope & Honest Limitations

- **Default `llama-server` unified KV cache (`kv_rows != nullptr`):** On `571cefa`, automatic slot selection (`n_parallel = -1`) can re-enable unified KV even with `-no-kvu` alone; for a single-slot CPU server with contiguous KV, pass `-ngl 0 -np 1 -no-kvu -fa on` (server throughput has not been measured; activation also requires `neq3 == 1`, `nek1 >= 512`, `neq1 in 1..63`, matching `F16`/`F32` K/V, and GQA for `neq1 == 1`).
- **KV cache types & multi-sequence:** Covers contiguous `F16` and `F32` KV caches (`k->type == v->type`, `neq3 == 1`). Quantized KV (`Q8_0`/`Q4_0`) and multi-sequence decode (`neq3 > 1`) remain on existing paths.
- **Activation threshold (`nek1 >= 512`) & `64 MiB` thread-dependent cap:** Inherits `nek1 >= 512` from `use_split_kv_path` (unswept across small-core/ARM64 caches). The `64 MiB` shared-partials cap falls back above `32` threads (`33+`) at `H_q = 64, N = 63, DV = 128` and above `64` threads (`65+`) at `H_q = 32, N = 63, DV = 128`.
- **ISA & compiler coverage:** Verified on x86-64 GCC (AVX-512 and `zmm = 0` pure AVX2). Pure AVX2 speed was measured only on the earlier 2-file build on `7bc9394` (report Section 5.3): on 12-channel `EPYC 9655P` (`zmm = 0`), `Llama-3.1-8B tg64` at `32K` measured `0.974x` (`6.01x` on `pp5`, `1.44x` on `Qwen tg64`; `1.41x / 9.05x` on 2-channel `4564P`). ARM64 (Apple Silicon / Graviton / SVE), RISC-V RVV, SpacemiT, clang, MSVC, and ASan/UBSan are untested.
- **Long-prompt prefill (`neq1 >= 64`):** Untouched in the patch. Exploratory `-ub 60/63` prefill observations are documented separately in Section 8.2 of [`report/technical-report.md`](report/technical-report.md).

## License

MIT License — see [`LICENSE`](LICENSE).

Author: Alex Kamovich (Ultimamind).
