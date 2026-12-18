#!/usr/bin/env bash
# Reproducibility script for llama.cpp CPU Grouped Split-KV FlashAttention.
#
# Modes:
#   --mode quick (default):
#     Builds stock (native), patched (native + pure AVX2), and bitwise_probe (launch check);
#     checks 0 touched-file compiler warnings; strictly verifies zmm=0 on AVX2;
#     verifies ggml_compute_forward_flash_attn_ext_tiled disassembly parity (strict for 7-file patches,
#     diagnostic-only for historical --variant v2);
#     runs test-backend-ops (CPU FLASH_ATTN_EXT) on native and pure AVX2 with explicit backend concurrency;
#     writes ${RUN_DIR}/repro_quick_summary.json.
#
#   --mode full:
#     Runs everything in quick, PLUS:
#     builds stock (pure AVX2, zmm=0 + AVX2 disassembly parity) and REPACK=OFF (stock & patched + bitwise_probe);
#     when MODEL_GGUF is provided:
#       - runs 3 interleaved cyclic llama-bench launches (-r 2, -o json) comparing stock_auto, stock_fa_off, patched_auto
#       - runs pure AVX2 speed comparison (stock-avx2 vs patched-avx2, -fa 1)
#       - runs bitwise_probe on stock-repack-off and patched-repack-off (--out-json)
#     when WIKITEXT_FILE is also provided:
#       - runs paired llama-perplexity (-c 2048 -b 32 -ub 32 --chunks 8 -fa on and -b 5 -ub 5 --chunks 2 -fa on)
#       - requires a final PPL estimate in every log (none is an error; fewer chunks than requested is reported as incomplete)
#     writes structured results strictly from this run into ${RUN_DIR}/repro_full_results.json.
#
# Usage:
#   ./scripts/reproduce.sh [--mode quick|full] [--variant final|v2] [--workdir DIR] \
#                          [--commit SHA] [--threads N] [--cpu-list LIST] [--jobs N] [--force]
#
# Optional environment variables:
#   MODEL_GGUF=/path/to/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
#   WIKITEXT_FILE=/path/to/wiki.test.raw

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPANION_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="quick"
VARIANT="final"
WORKDIR="/tmp/llama-grouped-split-kv-quick"
BASE_COMMIT="571cefad8a0a65ffe1301f55d919b841d0da36bb"
THREADS="${THREADS:-8}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
CPU_LIST="${CPU_LIST:-}"
FORCE=0

usage() {
  cat <<EOF
Usage: $0 [--mode quick|full] [--variant final|v2] [--workdir DIR] [--commit SHA] [--threads N] [--cpu-list LIST] [--jobs N] [--force]

Options:
  --mode quick|full     Verification mode (default: quick)
  --variant final|v2    Patch variant: 'final' (7-file separate TU, default) or 'v2' (historical 5-file ops.cpp patch on 7bc9394)
  --workdir DIR         Build and output directory (default: /tmp/llama-grouped-split-kv-quick)
  --commit SHA          Full upstream llama.cpp commit SHA (default: 571cefad8a0a65ffe1301f55d919b841d0da36bb;
                        use 7bc939427c7bb76d770e90d944790db5bc3eabfd for archived 7-file or v2 runs)
  --threads N           Runtime threads for tests and benchmarks (default: 8)
  --cpu-list LIST       Optional CPU list for taskset -c physical-core pinning (e.g. 0-7)
  --jobs N              Parallel CMake build jobs (default: nproc)
  --force               Allow replacing an existing llama-patched directory inside --workdir
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)      MODE="$2"; shift 2 ;;
    --variant)   VARIANT="$2"; shift 2 ;;
    --workdir)   WORKDIR="$2"; shift 2 ;;
    --commit)    BASE_COMMIT="$2"; shift 2 ;;
    --threads)   THREADS="$2"; shift 2 ;;
    --cpu-list)  CPU_LIST="$2"; shift 2 ;;
    --jobs)      BUILD_JOBS="$2"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${MODE}" != "quick" && "${MODE}" != "full" ]]; then
  echo "ERROR: --mode must be 'quick' or 'full' (got '${MODE}')" >&2
  exit 2
fi
if [[ "${VARIANT}" != "final" && "${VARIANT}" != "v2" ]]; then
  echo "ERROR: --variant must be 'final' or 'v2' (got '${VARIANT}')" >&2
  exit 2
fi

if [[ "${VARIANT}" == "v2" ]]; then
  BASE_COMMIT="7bc939427c7bb76d770e90d944790db5bc3eabfd"
  PATCH_FILE="${COMPANION_DIR}/patch/grouped_single_tu_v2.diff"
  STRICT_PARITY=0
elif [[ "${BASE_COMMIT}" == 7bc9394* ]]; then
  BASE_COMMIT="7bc939427c7bb76d770e90d944790db5bc3eabfd"
  PATCH_FILE="${COMPANION_DIR}/patch/grouped-split-kv-7bc939427c7b.diff"
  STRICT_PARITY=1
else
  PATCH_FILE="${COMPANION_DIR}/patch/grouped-split-kv-master-571cefa.diff"
  STRICT_PARITY=1
fi
PROBE_SRC="${COMPANION_DIR}/scripts/bitwise_probe.cpp"

for req in "${PATCH_FILE}" "${PROBE_SRC}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Required file missing: ${req}" >&2
    exit 1
  fi
done
for cmd in git cmake objdump nm python3 diff; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: Required tool not found in PATH: ${cmd}" >&2
    exit 1
  fi
done

PIN_CMD=()
if [[ -n "${CPU_LIST}" ]]; then
  if ! command -v taskset >/dev/null 2>&1; then
    echo "ERROR: --cpu-list requested but 'taskset' is not installed" >&2
    exit 1
  fi
  PIN_CMD=(taskset -c "${CPU_LIST}")
fi

run_pinned() {
  if [[ ${#PIN_CMD[@]} -gt 0 ]]; then
    "${PIN_CMD[@]}" "$@"
  else
    "$@"
  fi
}

# test-backend-ops sets CPU backend threads to max(1, TEST_ARG_HARDWARE_CONCURRENCY / 2)
HW_CONC=$(( THREADS * 2 ))

RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
RUN_DIR="${WORKDIR}/run_${MODE}_${VARIANT}_${RUN_STAMP}"
mkdir -p "${WORKDIR}" "${RUN_DIR}"

echo "==> Mode:          ${MODE} (variant: ${VARIANT})"
echo "==> Workdir:       ${WORKDIR}"
echo "==> Run dir:       ${RUN_DIR}"
echo "==> Base commit:   ${BASE_COMMIT}"
echo "==> Patch:         ${PATCH_FILE}"
echo "==> Threads:       ${THREADS} (TEST_ARG_HARDWARE_CONCURRENCY=${HW_CONC}, build jobs=${BUILD_JOBS}, cpu-list=${CPU_LIST:-unpinned})"

# Check the overwrite guard before the stock tree is touched
if [[ -e "${WORKDIR}/llama-patched" && "${FORCE}" -ne 1 ]]; then
  echo "ERROR: ${WORKDIR}/llama-patched already exists. Refusing to overwrite without --force." >&2
  exit 1
fi

if [[ ! -d "${WORKDIR}/llama-stock/.git" ]]; then
  echo "==> Cloning ggml-org/llama.cpp into ${WORKDIR}/llama-stock"
  git clone --no-checkout https://github.com/ggml-org/llama.cpp.git "${WORKDIR}/llama-stock"
fi
if ! git -C "${WORKDIR}/llama-stock" cat-file -e "${BASE_COMMIT}^{commit}" 2>/dev/null; then
  git -C "${WORKDIR}/llama-stock" fetch --depth=1 origin "${BASE_COMMIT}" || git -C "${WORKDIR}/llama-stock" fetch origin
fi
# Local edits in a reused stock tree would go into both builds; stop instead of discarding them
if ! git -C "${WORKDIR}/llama-stock" diff --quiet; then
  echo "ERROR: ${WORKDIR}/llama-stock has local modifications. Use a clean --workdir." >&2
  exit 1
fi
git -C "${WORKDIR}/llama-stock" checkout --detach "${BASE_COMMIT}"

rm -rf "${WORKDIR}/llama-patched"
cp -a "${WORKDIR}/llama-stock" "${WORKDIR}/llama-patched"
git -C "${WORKDIR}/llama-patched" apply --check "${PATCH_FILE}"
git -C "${WORKDIR}/llama-patched" apply "${PATCH_FILE}"

build_variant() {
  local src_dir="$1"
  local build_dir="$2"
  local isa_mode="$3"
  local repack_mode="$4"
  local with_probe="$5"
  local log_file="$6"

  local isa_flags=()
  if [[ "${isa_mode}" == "native" ]]; then
    isa_flags=(-DGGML_NATIVE=ON)
  elif [[ "${isa_mode}" == "avx2" ]]; then
    isa_flags=(
      -DGGML_NATIVE=OFF
      -DGGML_AVX=ON
      -DGGML_AVX2=ON
      -DGGML_FMA=ON
      -DGGML_F16C=ON
      -DGGML_AVX512=OFF
      -DGGML_AVX512_VBMI=OFF
      -DGGML_AVX512_VNNI=OFF
      -DGGML_AVX512_BF16=OFF
      -DGGML_AVX_VNNI=OFF
    )
  else
    echo "ERROR: Unknown ISA mode: ${isa_mode}" >&2
    exit 1
  fi

  cmake -S "${src_dir}" -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_CPU_REPACK="${repack_mode}" \
    -DLLAMA_CURL=OFF \
    -DCMAKE_CXX_FLAGS="-Wsign-compare" \
    -DCMAKE_C_FLAGS="-Wsign-compare" \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=OFF \
    "${isa_flags[@]}" >/dev/null

  cmake --build "${build_dir}" --target llama-bench llama-perplexity test-backend-ops -j "${BUILD_JOBS}" > "${log_file}" 2>&1

  if [[ "${with_probe}" == "ON" ]]; then
    local libs
    mapfile -t libs < <(find "${build_dir}" -type f \( -name "libllama.a" -o -name "libggml.a" -o -name "libggml-cpu.a" -o -name "libggml-base.a" \) | sort)
    if [[ ${#libs[@]} -lt 4 ]]; then
      echo "ERROR: Expected static llama/ggml libraries under ${build_dir} for bitwise_probe" >&2
      exit 1
    fi
    c++ -std=c++17 -O2 -Wsign-compare -Wno-deprecated-declarations \
      -I"${src_dir}/include" -I"${src_dir}/ggml/include" \
      "${PROBE_SRC}" \
      -Wl,--start-group "${libs[@]}" -Wl,--end-group \
      -fopenmp -lpthread -lm -ldl \
      -o "${build_dir}/bin/bitwise_probe" >> "${log_file}" 2>&1
  fi
}

find_bin() {
  local build_dir="$1"
  local name="$2"
  local found
  found=$(find "${build_dir}" -maxdepth 3 -type f -name "${name}" | head -n 1)
  if [[ -z "${found}" || ! -x "${found}" ]]; then
    echo "ERROR: Built executable '${name}' not found under ${build_dir}" >&2
    exit 1
  fi
  echo "${found}"
}

check_zmm_zero() {
  local bin="$1"
  local out_file="$2"
  objdump -d "${bin}" > "${out_file}"
  if [[ ! -s "${out_file}" ]]; then
    echo "ERROR: objdump produced empty output for ${bin}" >&2
    exit 1
  fi
  local count=0
  count=$(grep -cE '\bzmm[0-9]+\b' "${out_file}" || true)
  echo "${count}"
}

extract_tiled_mnemonics() {
  local bin="$1"
  local out_file="$2"
  local sym
  sym=$(nm --defined-only "${bin}" | awk '!found && /ggml_compute_forward_flash_attn_ext_tiled/{print $3; found=1}')
  if [[ -z "${sym}" ]]; then
    echo "ERROR: Symbol ggml_compute_forward_flash_attn_ext_tiled not found in ${bin}" >&2
    return 1
  fi
  # Normalize away raw bytes, instruction addresses, and linked symbol / RIP-relative addresses (POSIX awk / python3)
  objdump -d --no-show-raw-insn --disassemble="${sym}" "${bin}" \
    | python3 -c '
import re, sys
for line in sys.stdin:
    m = re.match(r"^\s+[0-9a-f]+:\s+(.*)$", line)
    if not m:
        continue
    inst = m.group(1)
    inst = re.sub(r"#.*$", "", inst)
    inst = re.sub(r"\b[0-9a-f]{5,}\b", "<ADDR>", inst)
    inst = re.sub(r"0x[0-9a-f]+\(%rip\)", "<RIP>(%rip)", inst)
    print(inst.strip())
' > "${out_file}"
  if [[ ! -s "${out_file}" ]]; then
    echo "ERROR: Empty disassembly for symbol ${sym} in ${bin}" >&2
    return 1
  fi
}

PARITY_RESULT=""
verify_tiled_parity() {
  local label="$1"
  local stock_bin="$2"
  local patch_bin="$3"
  local s_file="${RUN_DIR}/disasm_${label}_stock.txt"
  local p_file="${RUN_DIR}/disasm_${label}_patched.txt"
  extract_tiled_mnemonics "${stock_bin}" "${s_file}"
  extract_tiled_mnemonics "${patch_bin}" "${p_file}"

  local s_insns p_insns s_calls p_calls mnem_equal=0
  s_insns=$(wc -l < "${s_file}")
  p_insns=$(wc -l < "${p_file}")
  s_calls=$(grep -cE 'call.*simd_gemm' "${s_file}" || true)
  p_calls=$(grep -cE 'call.*simd_gemm' "${p_file}" || true)
  if diff -q "${s_file}" "${p_file}" >/dev/null 2>&1; then
    mnem_equal=1
  fi

  local parity_ok=0
  if [[ "${s_insns}" -eq "${p_insns}" && "${s_calls}" -eq 0 && "${p_calls}" -eq 0 && "${mnem_equal}" -eq 1 ]]; then
    parity_ok=1
  fi

  echo "    [${label}] flash_attn_ext_tiled: stock=${s_insns} insns (${s_calls} simd_gemm calls) | patched=${p_insns} insns (${p_calls} simd_gemm calls) | mnemonics_identical=${mnem_equal}"
  if [[ "${STRICT_PARITY}" -eq 1 ]]; then
    if [[ "${parity_ok}" -ne 1 ]]; then
      echo "ERROR: [${label}] flash_attn_ext_tiled parity check FAILED (strict mode)!" >&2
      diff -u "${s_file}" "${p_file}" | head -n 40 >&2 || true
      exit 1
    fi
  else
    echo "    [${label}] Diagnostic-only parity mode (--variant v2): difference expected due to single-TU ops.cpp inlining."
  fi
  PARITY_RESULT="${s_insns}:${p_insns}:${s_calls}:${p_calls}:${mnem_equal}:${parity_ok}"
}

echo "==> [quick] Building stock (native), patched (native + bitwise_probe), patched (pure AVX2)..."
build_variant "${WORKDIR}/llama-stock"   "${WORKDIR}/build-stock-native"   "native" "ON"  "OFF" "${RUN_DIR}/build-stock-native.log"
build_variant "${WORKDIR}/llama-patched" "${WORKDIR}/build-patched-native" "native" "ON"  "ON"  "${RUN_DIR}/build-patched-native.log"
build_variant "${WORKDIR}/llama-patched" "${WORKDIR}/build-patched-avx2"   "avx2"   "ON"  "OFF" "${RUN_DIR}/build-patched-avx2.log"

STOCK_NAT_BENCH=$(find_bin "${WORKDIR}/build-stock-native"   "llama-bench")
PATCH_NAT_BENCH=$(find_bin "${WORKDIR}/build-patched-native" "llama-bench")
PATCH_AVX_BENCH=$(find_bin "${WORKDIR}/build-patched-avx2"   "llama-bench")
PATCH_NAT_TEST=$(find_bin  "${WORKDIR}/build-patched-native" "test-backend-ops")
PATCH_AVX_TEST=$(find_bin  "${WORKDIR}/build-patched-avx2"   "test-backend-ops")
PATCH_NAT_PROBE=$(find_bin "${WORKDIR}/build-patched-native" "bitwise_probe")

echo "==> Checking touched-file compiler warnings..."
if grep -E "warning:" "${RUN_DIR}/build-patched-native.log" "${RUN_DIR}/build-patched-avx2.log" \
   | grep -E "ops\.cpp|ops\.h|ggml-cpu\.c|spacemit/ime\.cpp|flash-attn-grouped\.cpp|test-backend-ops\.cpp|bitwise_probe\.cpp"; then
  echo "ERROR: Compiler warnings detected in touched files!" >&2
  exit 1
fi
echo "    Touched-file warnings: 0"

echo "==> Verifying bitwise_probe binary launch check (--self-test; numerical probe runs in --mode full with MODEL_GGUF)..."
"${PATCH_NAT_PROBE}" --build-tag "patched_native_${VARIANT}" --self-test

echo "==> Verifying pure AVX2 build contains zero zmm registers..."
PATCH_AVX_ZMM=$(check_zmm_zero "${PATCH_AVX_BENCH}" "${RUN_DIR}/disasm_patched_avx2_all.txt")
echo "    patched-avx2 zmm instruction count: ${PATCH_AVX_ZMM}"
if [[ "${PATCH_AVX_ZMM}" -ne 0 ]]; then
  echo "ERROR: Expected 0 zmm instructions in patched-avx2 build (found ${PATCH_AVX_ZMM})!" >&2
  exit 1
fi

echo "==> Verifying ggml_compute_forward_flash_attn_ext_tiled disassembly parity (native)..."
verify_tiled_parity "native" "${STOCK_NAT_BENCH}" "${PATCH_NAT_BENCH}"
NAT_PARITY="${PARITY_RESULT}"

echo "==> Running test-backend-ops (CPU FLASH_ATTN_EXT, backend threads=${THREADS}) on native build..."
TEST_ARG_HARDWARE_CONCURRENCY="${HW_CONC}" OMP_NUM_THREADS="${THREADS}" \
  run_pinned "${PATCH_NAT_TEST}" test -b CPU -o FLASH_ATTN_EXT > "${RUN_DIR}/test_native.log" 2>&1
NAT_TEST_LINE=$(grep -E "tests passed" "${RUN_DIR}/test_native.log" | tail -n 1)
echo "    native: ${NAT_TEST_LINE}"

echo "==> Running test-backend-ops (CPU FLASH_ATTN_EXT, backend threads=${THREADS}) on pure AVX2 build..."
TEST_ARG_HARDWARE_CONCURRENCY="${HW_CONC}" OMP_NUM_THREADS="${THREADS}" \
  run_pinned "${PATCH_AVX_TEST}" test -b CPU -o FLASH_ATTN_EXT > "${RUN_DIR}/test_avx2.log" 2>&1
AVX_TEST_LINE=$(grep -E "tests passed" "${RUN_DIR}/test_avx2.log" | tail -n 1)
echo "    avx2:   ${AVX_TEST_LINE}"

if [[ "${MODE}" == "quick" ]]; then
  python3 - "${RUN_DIR}" "${BASE_COMMIT}" "${VARIANT}" "${THREADS}" "${HW_CONC}" "${PATCH_AVX_ZMM}" "${NAT_PARITY}" "${NAT_TEST_LINE}" "${AVX_TEST_LINE}" <<'PY'
import json, pathlib, sys
rd, commit, variant, threads, hw_conc, zmm, parity, t_nat, t_avx = sys.argv[1:10]
s_i, p_i, s_c, p_c, m_eq, p_ok = [int(x) for x in parity.split(":")]
summary = {
    "mode": "quick",
    "variant": variant,
    "base_commit": commit,
    "threads": int(threads),
    "test_arg_hardware_concurrency": int(hw_conc),
    "touched_file_warnings": 0,
    "patched_avx2_zmm_count": int(zmm),
    "flash_attn_ext_tiled_parity_native": {
        "stock_insns": s_i,
        "patched_insns": p_i,
        "stock_simd_gemm_calls": s_c,
        "patched_simd_gemm_calls": p_c,
        "mnemonics_identical": bool(m_eq),
        "parity_ok": bool(p_ok),
    },
    "test_backend_ops_native": t_nat.strip(),
    "test_backend_ops_avx2": t_avx.strip(),
    "bitwise_probe_launch_check": "OK",
}
out = pathlib.Path(rd) / "repro_quick_summary.json"
out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"==> Wrote {out}")
PY
  echo "==> Quick verification finished successfully."
  exit 0
fi

# ==============================================================================
# FULL MODE: stock-avx2 + REPACK=OFF builds, 3 interleaved cyclic launches,
# pure AVX2 speed comparison, bitwise_probe, optional perplexity, isolated JSON
# ==============================================================================
echo "==> [full] Building stock (pure AVX2) and REPACK=OFF (stock + patched with bitwise_probe)..."
build_variant "${WORKDIR}/llama-stock"   "${WORKDIR}/build-stock-avx2"        "avx2"   "ON"  "OFF" "${RUN_DIR}/build-stock-avx2.log"
build_variant "${WORKDIR}/llama-stock"   "${WORKDIR}/build-stock-repack-off"  "native" "OFF" "ON"  "${RUN_DIR}/build-stock-repack-off.log"
build_variant "${WORKDIR}/llama-patched" "${WORKDIR}/build-patched-repack-off" "native" "OFF" "ON" "${RUN_DIR}/build-patched-repack-off.log"

STOCK_AVX_BENCH=$(find_bin "${WORKDIR}/build-stock-avx2"         "llama-bench")
STOCK_REPACK_PROBE=$(find_bin "${WORKDIR}/build-stock-repack-off"   "bitwise_probe")
PATCH_REPACK_PROBE=$(find_bin "${WORKDIR}/build-patched-repack-off" "bitwise_probe")
STOCK_NAT_PPL=$(find_bin   "${WORKDIR}/build-stock-native"       "llama-perplexity")
PATCH_NAT_PPL=$(find_bin   "${WORKDIR}/build-patched-native"     "llama-perplexity")

STOCK_AVX_ZMM=$(check_zmm_zero "${STOCK_AVX_BENCH}" "${RUN_DIR}/disasm_stock_avx2_all.txt")
if [[ "${STOCK_AVX_ZMM}" -ne 0 ]]; then
  echo "ERROR: Expected 0 zmm instructions in stock-avx2 build (found ${STOCK_AVX_ZMM})!" >&2
  exit 1
fi
verify_tiled_parity "avx2" "${STOCK_AVX_BENCH}" "${PATCH_AVX_BENCH}"
AVX_PARITY="${PARITY_RESULT}"

RAN_BENCH=0
RAN_PPL=0

if [[ -n "${MODEL_GGUF:-}" ]]; then
  RAN_BENCH=1
  echo "==> [full] Running 3 interleaved cyclic llama-bench launches at 32K (t=${THREADS})..."
  ARMS=("stock_auto" "stock_fa_off" "patched_auto")
  for launch in 0 1 2; do
    for offset in 0 1 2; do
      idx=$(( (launch + offset) % 3 ))
      arm="${ARMS[$idx]}"
      out_json="${RUN_DIR}/bench_32k_launch${launch}_${arm}.json"
      echo "    launch ${launch} -> ${arm}"
      if [[ "${arm}" == "stock_auto" ]]; then
        run_pinned "${STOCK_NAT_BENCH}" -m "${MODEL_GGUF}" -t "${THREADS}" -r 2 -o json \
          -d 32768 -p 2,3,5,9,17,33,63,512 -n 64 > "${out_json}"
      elif [[ "${arm}" == "stock_fa_off" ]]; then
        run_pinned "${STOCK_NAT_BENCH}" -m "${MODEL_GGUF}" -t "${THREADS}" -r 2 -fa 0 -o json \
          -d 32768 -p 2,3,5,9,17,33,63,512 -n 64 > "${out_json}"
      else
        run_pinned "${PATCH_NAT_BENCH}" -m "${MODEL_GGUF}" -t "${THREADS}" -r 2 -o json \
          -d 32768 -p 2,3,5,9,17,33,63,512 -n 64 > "${out_json}"
      fi
    done
  done

  echo "==> [full] Running pure AVX2 (zmm=0) speed comparison (stock-avx2 vs patched-avx2)..."
  run_pinned "${STOCK_AVX_BENCH}" -m "${MODEL_GGUF}" -t "${THREADS}" -r 2 -fa 1 -o json \
    -d 0,8192,32768 -p 5 -n 64 > "${RUN_DIR}/bench_avx2_stock.json"
  run_pinned "${PATCH_AVX_BENCH}" -m "${MODEL_GGUF}" -t "${THREADS}" -r 2 -fa 1 -o json \
    -d 0,8192,32768 -p 5 -n 64 > "${RUN_DIR}/bench_avx2_patched.json"

  echo "==> [full] Running numerical bitwise_probe (REPACK=OFF) on stock and patched..."
  run_pinned "${STOCK_REPACK_PROBE}" --model "${MODEL_GGUF}" --threads "${THREADS}" --prefix 32000 --fa 1 \
    --build-tag "stock_repack_off" --out-json "${RUN_DIR}/bitwise_probe_stock.json"
  run_pinned "${PATCH_REPACK_PROBE}" --model "${MODEL_GGUF}" --threads "${THREADS}" --prefix 32000 --fa 1 \
    --build-tag "patched_repack_off" --out-json "${RUN_DIR}/bitwise_probe_patched.json"
else
  echo "==> [full] MODEL_GGUF not set; skipping llama-bench and bitwise_probe runtime measurements."
fi

# tag:batch:chunks
PPL_CONFIGS=("b32:32:8" "b5:5:2")
if [[ -n "${MODEL_GGUF:-}" && -n "${WIKITEXT_FILE:-}" ]]; then
  echo "==> [full] Running paired WikiText-2 llama-perplexity..."
  for cfg in "${PPL_CONFIGS[@]}"; do
    IFS=: read -r tag bs chunks <<< "${cfg}"
    run_pinned "${STOCK_NAT_PPL}" -m "${MODEL_GGUF}" -f "${WIKITEXT_FILE}" -t "${THREADS}" \
      -c 2048 -b "${bs}" -ub "${bs}" --chunks "${chunks}" -fa on \
      > "${RUN_DIR}/ppl_${tag}_stock.log" 2>&1
    run_pinned "${PATCH_NAT_PPL}" -m "${MODEL_GGUF}" -f "${WIKITEXT_FILE}" -t "${THREADS}" \
      -c 2048 -b "${bs}" -ub "${bs}" --chunks "${chunks}" -fa on \
      > "${RUN_DIR}/ppl_${tag}_patched.log" 2>&1
  done
  RAN_PPL=1
else
  echo "==> [full] WIKITEXT_FILE (or MODEL_GGUF) not set; skipping llama-perplexity."
fi

# The summary step exits 3 for an incomplete perplexity sample and 4 for a missing perplexity result
RESULT_STATUS=0
python3 - "${RUN_DIR}" "${BASE_COMMIT}" "${VARIANT}" "${THREADS}" "${HW_CONC}" "${CPU_LIST}" \
  "${PATCH_AVX_ZMM}" "${STOCK_AVX_ZMM}" "${NAT_PARITY}" "${AVX_PARITY}" \
  "${NAT_TEST_LINE}" "${AVX_TEST_LINE}" "${RAN_BENCH}" "${RAN_PPL}" "${PPL_CONFIGS[*]}" <<'PY' || RESULT_STATUS=$?
import json, math, pathlib, re, sys
rd, commit, variant, threads, hw_conc, cpu_list, pzmm, szmm, npar, apar, t_nat, t_avx, ran_b, ran_p, ppl_cfg = sys.argv[1:16]
rd_p = pathlib.Path(rd)

def parse_parity(s):
    a, b, c, d, e, f = [int(x) for x in s.split(":")]
    return {
        "stock_insns": a,
        "patched_insns": b,
        "stock_simd_gemm_calls": c,
        "patched_simd_gemm_calls": d,
        "mnemonics_identical": bool(e),
        "parity_ok": bool(f),
    }

def parse_ppl_log(text, requested):
    # llama-perplexity can exit 0 without a result (too few tokens, decode error)
    chunks = re.findall(r"\[\d+\]\d+\.\d+,", text)
    final = re.findall(r"Final estimate: PPL = (\d+(?:\.\d+)?) \+/- (\d+(?:\.\d+)?)", text)
    ppl = float(final[-1][0]) if final else None
    valid = ppl is not None and math.isfinite(ppl) and ppl > 0.0
    if not valid or len(chunks) == 0 or len(chunks) > requested:
        status = "failed"
    elif len(chunks) < requested:
        status = "incomplete"
    else:
        status = "ok"
    return {
        "requested_chunks": requested,
        "actual_chunks": len(chunks),
        "final_ppl": ppl if valid else None,
        "final_ppl_stderr": float(final[-1][1]) if valid else None,
        "status": status,
    }

skipped = []
if not int(ran_b):
    skipped.extend(["benchmarks_32k_3launch", "benchmarks_avx2", "bitwise_probes"])
if not int(ran_p):
    skipped.extend(["perplexity_results", "perplexity_logs"])

out = {
    "mode": "full",
    "variant": variant,
    "base_commit": commit,
    "threads": int(threads),
    "test_arg_hardware_concurrency": int(hw_conc),
    "cpu_list": cpu_list or None,
    "touched_file_warnings": 0,
    "patched_avx2_zmm_count": int(pzmm),
    "stock_avx2_zmm_count": int(szmm),
    "flash_attn_ext_tiled_parity_native": parse_parity(npar),
    "flash_attn_ext_tiled_parity_avx2": parse_parity(apar),
    "test_backend_ops_native": t_nat.strip(),
    "test_backend_ops_avx2": t_avx.strip(),
    "bitwise_probe_launch_check": "OK",
    "skipped_sections": skipped,
    "benchmarks_32k_3launch": {},
    "benchmarks_avx2": {},
    "bitwise_probes": {},
    "perplexity_status": "skipped",
    "perplexity_results": {},
    "perplexity_logs": {},
}

if int(ran_b):
    for p in sorted(rd_p.glob("bench_32k_launch*.json")):
        out["benchmarks_32k_3launch"][p.stem] = json.loads(p.read_text(encoding="utf-8"))
    for p in sorted(rd_p.glob("bench_avx2_*.json")):
        out["benchmarks_avx2"][p.stem] = json.loads(p.read_text(encoding="utf-8"))
    for p in sorted(rd_p.glob("bitwise_probe_*.json")):
        out["bitwise_probes"][p.stem] = json.loads(p.read_text(encoding="utf-8"))
if int(ran_p):
    rank = {"ok": 0, "incomplete": 1, "failed": 2}
    worst = "ok"
    for cfg in ppl_cfg.split():
        tag, _, n_req = cfg.split(":")
        pair = {}
        for arm in ("stock", "patched"):
            p = rd_p / f"ppl_{tag}_{arm}.log"
            text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
            pair[arm] = parse_ppl_log(text, int(n_req))
            out["perplexity_logs"][p.stem] = text[-2000:]
        pair["status"] = max(pair["stock"]["status"], pair["patched"]["status"], key=rank.get)
        if pair["stock"]["actual_chunks"] != pair["patched"]["actual_chunks"]:
            pair["status"] = "failed"
        out["perplexity_results"][tag] = pair
        worst = max(worst, pair["status"], key=rank.get)
        print(f"    perplexity {tag}: stock PPL = {pair['stock']['final_ppl']} ({pair['stock']['actual_chunks']}/{n_req} chunks), "
              f"patched PPL = {pair['patched']['final_ppl']} ({pair['patched']['actual_chunks']}/{n_req} chunks) -> {pair['status']}")
    out["perplexity_status"] = worst

dst = rd_p / "repro_full_results.json"
dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(f"==> Wrote {dst}")
sys.exit({"skipped": 0, "ok": 0, "incomplete": 3, "failed": 4}[out["perplexity_status"]])
PY

case "${RESULT_STATUS}" in
  0)
    echo "==> Full reproduction finished successfully."
    ;;
  3)
    echo "==> Full reproduction finished, but the llama-perplexity sample is INCOMPLETE (fewer chunks than requested, see perplexity_results in repro_full_results.json)."
    ;;
  4)
    echo "ERROR: llama-perplexity gave no valid result (see perplexity_results in repro_full_results.json)." >&2
    exit 1
    ;;
  *)
    echo "ERROR: Writing repro_full_results.json failed (exit code ${RESULT_STATUS})." >&2
    exit 1
    ;;
esac
