#!/usr/bin/env bash
# End-to-end reproducible verification gate for hnswlib rattle-opt + native C++ backport.
# Uses portable paths ($RATTLE_DSP, $REPO_ROOT, $RATTLE_BAZEL_DISK_CACHE).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RATTLE_OPT_DIR="$REPO_ROOT/rattle_opt"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
CACHE_DIR="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
TOPIC_BRANCH="${TOPIC_BRANCH:-perf/l2sqr-fma-multi-acc}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hnswlib-check-XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "=== 1. RATTLE PROOFS & SHARED LIBRARY ==="
(
    cd "$RATTLE_OPT_DIR"
    bazel test \
        --disk_cache="$CACHE_DIR" \
        --override_module=rattle="$RATTLE_DSP/rattle" \
        --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
        @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...
    bazel build \
        --disk_cache="$CACHE_DIR" \
        --override_module=rattle="$RATTLE_DSP/rattle" \
        --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
        //:hnswlib_bridge //:libhnswlib_rattle.so
    cp -f bazel-bin/libhnswlib_rattle.so "$WORK_DIR/libhnswlib_rattle.so"
    bazel shutdown
)

echo "=== 2. ZERO AXIOMS & ZERO DSP_CORE DUPLICATES ==="
if grep -rnE '\baxiom\b|proved\s*=\s*False|unsafe\s*\{' \
    "$RATTLE_OPT_DIR/base" "$RATTLE_OPT_DIR/opt" "$RATTLE_OPT_DIR/proofs" "$RATTLE_OPT_DIR/src"; then
    echo "FAIL: forbidden axiom/unsafe/proved=False found"
    exit 1
fi
if [ -f "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" ]; then
    dup_out="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RATTLE_OPT_DIR")"
    echo "$dup_out"
    if echo "$dup_out" | grep -q "hnswlib"; then
        echo "FAIL: dsp_core duplicate detected"
        exit 1
    fi
fi

echo "=== 3. OBJDUMP CODEGEN AUDIT ==="
ud2_cnt="$(objdump -d "$WORK_DIR/libhnswlib_rattle.so" | awk '/hnswlib_l2sqr_opt.*>:/,/^$/' | grep -c 'ud2' || true)"
fma_cnt="$(objdump -d "$WORK_DIR/libhnswlib_rattle.so" | awk '/hnswlib_l2sqr_opt.*>:/,/^$/' | grep -c 'vfmadd' || true)"
echo "hnswlib_l2sqr_opt: ud2=$ud2_cnt vfmadd=$fma_cnt"
[ "$ud2_cnt" -eq 0 ]
[ "$fma_cnt" -ge 4 ]

echo "=== 4. EXTRACT CLEAN TOPIC BRANCH & RUN MULTI-TARGET NATIVE CHECKS ==="
mkdir -p "$WORK_DIR/topic"
git -C "$REPO_ROOT" archive "$TOPIC_BRANCH" | tar -x -C "$WORK_DIR/topic"
WFLAGS="-Wall -Wextra -Wpedantic -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare"

# Zero rattle leakage check on topic branch
if [ -d "$WORK_DIR/topic/rattle_opt" ]; then
    echo "FAIL: rattle_opt/ leaked onto $TOPIC_BRANCH"
    exit 1
fi

for cfg in \
    "g++:-O3 -std=c++11" \
    "g++:-O3 -std=c++17" \
    "g++:-O3 -std=c++11 -mavx2 -mfma" \
    "g++:-O3 -std=c++11 -march=native" \
    "g++:-O3 -std=c++11 -DNO_MANUAL_VECTORIZATION" \
    "g++:-O3 -std=c++11 -fno-exceptions" \
    "g++:-O3 -std=c++11 -march=native -fsanitize=address,undefined -DHNSWLIB_USE_PREFETCH=0"; do
    cxx="${cfg%%:*}"
    flags="${cfg#*:}"
    "$cxx" $flags $WFLAGS -I"$WORK_DIR/topic" "$WORK_DIR/topic/tests/cpp/l2_space_simd_test.cpp" -o "$WORK_DIR/t_bin"
    "$WORK_DIR/t_bin"
done

if command -v clang++ >/dev/null 2>&1; then
    for flags in \
        "-O3 -std=c++11" \
        "-O3 -std=c++11 -mavx2 -mfma" \
        "-O3 -std=c++11 -march=native" \
        "-O3 -std=c++11 -march=native -fsanitize=address,undefined -DHNSWLIB_USE_PREFETCH=0"; do
        clang++ $flags $WFLAGS -I"$WORK_DIR/topic" "$WORK_DIR/topic/tests/cpp/l2_space_simd_test.cpp" -o "$WORK_DIR/t_bin"
        "$WORK_DIR/t_bin"
    done
fi

echo "=== 5. DIRECT C++ FFI PARITY ==="
g++ -O3 -std=c++11 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter \
    -I"$WORK_DIR/topic" -I"$RATTLE_OPT_DIR/include" \
    "$RATTLE_OPT_DIR/harness/test_rattle_ffi.cpp" \
    -L"$WORK_DIR" -Wl,-rpath,"$WORK_DIR" -lhnswlib_rattle -lm \
    -o "$WORK_DIR/test_rattle_ffi"
"$WORK_DIR/test_rattle_ffi"
HNSWLIB_SIMD=avx "$WORK_DIR/test_rattle_ffi"
HNSWLIB_SIMD=sse "$WORK_DIR/test_rattle_ffi"

echo "=== 6. EMULATED AARCH64 (ZIG C++ + QEMU-AARCH64-STATIC) ==="
if command -v zig >/dev/null 2>&1 && command -v qemu-aarch64-static >/dev/null 2>&1; then
    zig c++ -target aarch64-linux-musl -O3 -std=c++11 -fno-fast-math \
        -I"$WORK_DIR/topic" "$WORK_DIR/topic/tests/cpp/l2_space_simd_test.cpp" -o "$WORK_DIR/arm64_def"
    qemu-aarch64-static "$WORK_DIR/arm64_def"
    zig c++ -target aarch64-linux-musl -O3 -std=c++11 -fno-fast-math -ffp-contract=off \
        -I"$WORK_DIR/topic" "$WORK_DIR/topic/tests/cpp/l2_space_simd_test.cpp" -o "$WORK_DIR/arm64_noc"
    qemu-aarch64-static "$WORK_DIR/arm64_noc"
fi

echo "=== 7. STACK FRAME AUDIT ==="
g++ -O3 -std=c++11 -march=native -I"$WORK_DIR/topic" -fstack-usage \
    -c "$WORK_DIR/topic/tests/cpp/l2_space_simd_test.cpp" -o "$WORK_DIR/su.o"
awk -F'\t' '$2 + 0 > 8192 { print "WARN/FAIL large stack:", $0; exit 1 }' "$WORK_DIR/su.su"

echo "PASS: all hnswlib rattle-opt and native backport checks passed!"
