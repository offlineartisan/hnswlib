#!/usr/bin/env bash
# Portable pinned CPU-0 benchmark comparing upstream/develop vs perf/l2sqr-fma-multi-acc
# and proved Rattle FFI kernels (libhnswlib_rattle.so).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RATTLE_OPT_DIR="$REPO_ROOT/rattle_opt"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
CACHE_DIR="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
WORK_DIR="${WORK_DIR:-$HOME/scratch/hnswlib-bench}"
TOPIC_BRANCH="${TOPIC_BRANCH:-perf/l2sqr-fma-multi-acc}"
BASE_REF="${BASE_REF:-upstream/develop}"

mkdir -p "$WORK_DIR/base_hdr" "$WORK_DIR/cand_hdr"

# Ensure libhnswlib_rattle.so is available
if [ ! -f "$WORK_DIR/libhnswlib_rattle.so" ]; then
    (
        cd "$RATTLE_OPT_DIR"
        bazel build \
            --disk_cache="$CACHE_DIR" \
            --override_module=rattle="$RATTLE_DSP/rattle" \
            --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
            //:libhnswlib_rattle.so
        cp -f bazel-bin/libhnswlib_rattle.so "$WORK_DIR/libhnswlib_rattle.so"
    )
fi

git -C "$REPO_ROOT" archive "$BASE_REF" hnswlib | tar -x -C "$WORK_DIR/base_hdr"
git -C "$REPO_ROOT" archive "$TOPIC_BRANCH" hnswlib | tar -x -C "$WORK_DIR/cand_hdr"

cat > "$WORK_DIR/base_kernels.cpp" << 'EOF'
#include "hnswlib/hnswlib.h"
extern "C" {
float base_l2_avx512(const void *a, const void *b, const void *q) { return hnswlib::L2SqrSIMD16ExtAVX512(a, b, q); }
float base_l2_avx(const void *a, const void *b, const void *q) { return hnswlib::L2SqrSIMD16ExtAVX(a, b, q); }
float base_l2_sse(const void *a, const void *b, const void *q) { return hnswlib::L2SqrSIMD16ExtSSE(a, b, q); }
}
EOF

cat > "$WORK_DIR/cand_kernels.cpp" << 'EOF'
#include "hnswlib/hnswlib.h"
extern "C" {
float cand_l2_avx512(const void *a, const void *b, const void *q) { return hnswlib::L2SqrSIMD16ExtAVX512(a, b, q); }
float cand_l2_avx(const void *a, const void *b, const void *q) { return hnswlib::L2SqrSIMD16ExtAVX(a, b, q); }
float cand_l2_sse(const void *a, const void *b, const void *q) { return hnswlib::L2SqrSIMD16ExtSSE(a, b, q); }
}
EOF

cat > "$WORK_DIR/ab_main.cpp" << 'EOF'
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "hnswlib_rattle.h"

extern "C" {
float base_l2_avx512(const void *, const void *, const void *);
float base_l2_avx(const void *, const void *, const void *);
float base_l2_sse(const void *, const void *, const void *);
float cand_l2_avx512(const void *, const void *, const void *);
float cand_l2_avx(const void *, const void *, const void *);
float cand_l2_sse(const void *, const void *, const void *);
}

using Fn = float (*)(const void *, const void *, const void *);

static uint64_t sm(uint64_t &s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rf(uint64_t &s) {
    return (float(uint32_t(sm(s) >> 40)) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

static void bench_pair(const char *tag, Fn fb, Fn fc, size_t dim) {
    uint64_t rng = 0xfeedfacecafebeefULL ^ dim;
    const size_t n_vec = 16;
    const size_t reps = 2048;
    const int rounds = 25;
    std::vector<float> q(dim), db(n_vec * dim);
    for (size_t i = 0; i < dim; ++i) q[i] = rf(rng);
    for (size_t i = 0; i < db.size(); ++i) db[i] = rf(rng);

    volatile float sink = 0.0f;
    for (int w = 0; w < 3; ++w) {
        for (size_t j = 0; j < n_vec; ++j) {
            sink = sink + fb(q.data(), db.data() + j * dim, &dim);
            sink = sink + fc(q.data(), db.data() + j * dim, &dim);
        }
    }
    std::vector<double> tb(rounds), tc(rounds), tro(rounds);
    const double calls = double(reps) * double(n_vec);
    for (int r = 0; r < rounds; ++r) {
        auto run_fn = [&](Fn fn) {
            auto t0 = std::chrono::steady_clock::now();
            float acc = 0.0f;
            for (size_t k = 0; k < reps; ++k)
                for (size_t j = 0; j < n_vec; ++j)
                    acc += fn(q.data(), db.data() + j * dim, &dim);
            auto t1 = std::chrono::steady_clock::now();
            sink = sink + acc;
            return std::chrono::duration<double, std::nano>(t1 - t0).count() / calls;
        };
        auto run_ropt = [&]() {
            auto t0 = std::chrono::steady_clock::now();
            float acc = 0.0f;
            for (size_t k = 0; k < reps; ++k)
                for (size_t j = 0; j < n_vec; ++j)
                    acc += hnswlib_rattle_l2sqr_opt(q.data(), dim, db.data() + j * dim, dim, dim);
            auto t1 = std::chrono::steady_clock::now();
            sink = sink + acc;
            return std::chrono::duration<double, std::nano>(t1 - t0).count() / calls;
        };
        if (r & 1) { tc[r] = run_fn(fc); tb[r] = run_fn(fb); }
        else       { tb[r] = run_fn(fb); tc[r] = run_fn(fc); }
        tro[r] = run_ropt();
    }
    (void)sink;
    std::sort(tb.begin(), tb.end());
    std::sort(tc.begin(), tc.end());
    std::sort(tro.begin(), tro.end());
    double mb = tb[rounds / 2], mc = tc[rounds / 2], mo = tro[rounds / 2];
    std::printf("%-10s dim=%4zu | base=%7.2f ns  cand=%7.2f ns  speedup=%5.2fx | rattle_opt=%7.2f ns\n",
                tag, dim, mb, mc, mb / mc, mo);
}

int main(int argc, char **argv) {
    std::printf("=== %s ===\n", argc > 1 ? argv[1] : "bench");
    const size_t dims[] = {64, 128, 384, 768, 1536};
    for (size_t d : dims) bench_pair("AVX512", base_l2_avx512, cand_l2_avx512, d);
    for (size_t d : dims) bench_pair("AVX",    base_l2_avx,    cand_l2_avx,    d);
    for (size_t d : dims) bench_pair("SSE",    base_l2_sse,    cand_l2_sse,    d);
    return 0;
}
EOF

run_config() {
    local name="$1"
    local cxx="$2"
    shift 2
    "$cxx" "$@" -std=c++11 -I"$WORK_DIR/base_hdr" -c "$WORK_DIR/base_kernels.cpp" -o "$WORK_DIR/b.o"
    "$cxx" "$@" -std=c++11 -I"$WORK_DIR/cand_hdr" -c "$WORK_DIR/cand_kernels.cpp" -o "$WORK_DIR/c.o"
    "$cxx" "$@" -std=c++11 -I"$RATTLE_OPT_DIR/include" "$WORK_DIR/ab_main.cpp" "$WORK_DIR/b.o" "$WORK_DIR/c.o" \
        -L"$WORK_DIR" -Wl,-rpath,"$WORK_DIR" -lhnswlib_rattle -lm -o "$WORK_DIR/ab_bin"
    taskset -c 0 "$WORK_DIR/ab_bin" "$name ($cxx $*)"
}

run_config "portable-default" g++ -O3
run_config "avx2-fma"         g++ -O3 -mavx2 -mfma
run_config "native-avx512"    g++ -O3 -march=native
if command -v clang++ >/dev/null 2>&1; then
    run_config "clang-native" clang++ -O3 -march=native
fi
