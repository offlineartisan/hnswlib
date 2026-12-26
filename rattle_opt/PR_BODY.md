> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

Users running `L2Space` on x86-64 CPUs with `dim >= 16` get 1.26x-1.97x faster SIMD distance kernels on `dim=64..1536`. On an AMD Ryzen 9 7900X3D, end-to-end `HierarchicalNSW` `dim=768` search is 11%-18% faster. Maximum relative error against exact `double` also drops by 1.42x-2.85x.

## What users get

Benchmarks ran on Linux x86-64 (AMD Ryzen 9 7900X3D, CPU 0 via `taskset -c 0`). Timings are interleaved A/B medians over 31 rounds against `develop` (`b3f1fcc`).

### Direct kernel timings (L1-resident 16-vector set, default portable `-O3` first)

| Build | Kernel | Dim | Before | After | Gain |
|---|---|---:|---:|---:|---:|
| GCC 16.2.1 `-O3` (default) | `L2SqrSIMD16ExtAVX512` | 64 | 8.37 ns | 6.66 ns | 1.26x |
| GCC 16.2.1 `-O3` (default) | `L2SqrSIMD16ExtAVX512` | 768 | 49.26 ns | 36.69 ns | 1.34x |
| GCC 16.2.1 `-O3` (default) | `L2SqrSIMD16ExtAVX` | 768 | 60.69 ns | 45.57 ns | 1.33x |
| GCC 16.2.1 `-O3` (default) | `L2SqrSIMD16ExtAVX` | 1536 | 124.43 ns | 90.85 ns | 1.37x |
| GCC 16.2.1 `-O3` (default) | `L2SqrSIMD16ExtSSE` | 768 | 141.77 ns | 91.90 ns | 1.54x |
| GCC 16.2.1 `-O3 -mavx2 -mfma` | `L2SqrSIMD16ExtAVX` | 768 | 61.08 ns | 41.46 ns | 1.47x |
| GCC 16.2.1 `-O3 -mavx2 -mfma` | `L2SqrSIMD16ExtAVX` | 1536 | 183.92 ns | 103.15 ns | 1.78x |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 16 | 5.32 ns | 3.53 ns | 1.51x |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 768 | 42.97 ns | 33.87 ns | 1.27x |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 1536 | 242.21 ns | 130.03 ns | 1.86x |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 128 | 10.33 ns | 7.26 ns | 1.42x |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX` | 1536 | 155.98 ns | 82.62 ns | 1.89x |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 1536 | 284.84 ns | 151.74 ns | 1.88x |

On a streaming 4096-vector scan, speedups track the same pattern. At `dim=768` (`-O3`), AVX-512 drops from 49.47 ns to 43.19 ns (1.15x). AVX drops from 61.26 ns to 45.98 ns (1.33x), and SSE drops from 120.37 ns to 83.81 ns (1.44x). With `-mavx2 -mfma`, streaming AVX at `dim=768` drops from 77.19 ns to 47.02 ns (1.64x). Streaming SSE at `dim=1536` (`-march=native`) reaches 1.97x on GCC and 1.96x on Clang.

End-to-end `HierarchicalNSW<float>` (`dim=768`, 2000 points, `M=16`, `ef_construction=100`, `ef=64`, 200 queries, 25 rounds, GCC 16.2.1):
- AVX-512 (`-O3 -march=native`): search drops from 20.435 ms to 18.353 ms (1.11x). Index build drops from 429.49 ms to 355.32 ms (1.21x).
- AVX2+FMA (`-O3 -mavx2 -mfma`): search drops from 22.251 ms to 18.861 ms (1.18x).
- SSE (`HNSWLIB_SIMD=sse`): search drops from 37.492 ms to 36.133 ms (1.04x).

**Small-dimension tradeoff:** At `dim=16` on `L2SqrSIMD16ExtSSE` under Clang 23.1.5 (`-O3 -march=native`), four accumulators add ~0.27 ns (3.13 ns to 3.40 ns L1, 0.92x, and 3.50 ns to 3.75 ns stream, 0.93x). GCC 16.2.1 is flat on `dim=16` SSE (3.46 ns to 3.48 ns). All dimensions `>= 64` speed up on both compilers and all three SIMD paths.

**Who sees no change:** `dim < 16`, `dim % 16 != 0 && dim % 4 == 0` (`L2SqrSIMD4Ext`), `InnerProductSpace`, `L2SpaceI`, scalar `-DNO_MANUAL_VECTORIZATION`, and ARM64 or non-x86 builds.

**Complete cost (GCC 16.2.1, minimal linked binary calling all three kernels):**
- Linked `.text` size grows by +56 B at `-O3` (`3303` to `3359` B) and +33 B at `-O3 -march=native` (`3291` to `3324` B).
- Stack usage (`-fstack-usage`) stays at `8` bytes (`static`) for every kernel, removing `TmpRes[16]` and `TmpRes[8]`.
- Runtime helper symbols (`nm -u`): 0 added.
- Source size: +38 net lines in `hnswlib/space_l2.h`, +173 lines in `tests/cpp/l2_space_simd_test.cpp`, and +1 line in `CMakeLists.txt`.

## What changed

- `hnswlib/space_l2.h`:
  - `L2SqrSIMD16ExtAVX512`: unrolled to 4 independent `__m512` accumulators (64 floats/iter plus 16-float tail). Enabled `_mm512_fmadd_ps` (previously commented out) and replaced `TmpRes[16]` with `_mm512_reduce_add_ps`.
  - `L2SqrSIMD16ExtAVX`: unrolled to 4 independent `__m256` accumulators (32 floats/iter plus 16-float tail). Used `_mm256_fmadd_ps` when `__FMA__` is defined, kept mul+add for pure AVX1, and replaced `TmpRes[8]` with a register reduction.
  - `L2SqrSIMD16ExtSSE`: split the 4x4-float loop across 4 independent `__m128` accumulators and replaced `TmpRes[8]` with a pure SSE1 register reduction.
  - Callers: `L2Space::get_dist_func()` reaches these kernels via `select_l2_wide_kernel()` and `L2SqrSIMD16ExtResiduals` inside `HierarchicalNSW<float>` and `BruteforceSearch<float>`.
- `tests/cpp/l2_space_simd_test.cpp` and `CMakeLists.txt`: added a unit test covering every dimension `1..=1536`, unaligned pointers, single-lane impulses, zero/identical vectors, and near-cancellation against an exact `double` reference.

## Testing

Multi-accumulator reassociation and FMA change floating-point rounding order relative to the unfused single-accumulator loop. Across 96 random pairs (`dim = 16, 32, ..., 1536`, GCC 16.2.1 `-O3 -mavx2 -mfma`), compared to exact `double`:
- `L2SqrSIMD16ExtSSE`: 72/96 outputs differed (max diff `3.052e-04` at `dim=1248`: old `854.1545`, new `854.1542`, exact `854.154192`). Max relative error dropped from `3.376e-07` to `1.186e-07` (64 closer, 8 farther, 24 tied).
- `L2SqrSIMD16ExtAVX`: 55/96 outputs differed (max diff `1.831e-04` at `dim=1360`: old `932.8399`, new `932.8401`, exact `932.840044`). Max relative error dropped from `1.783e-07` to `1.186e-07` (44 closer, 11 farther, 41 tied).
- `L2SqrSIMD16ExtAVX512`: 53/96 outputs differed (max diff `1.221e-04` at `dim=1008`: old `691.6091`, new `691.6089`, exact `691.60896`). Max relative error dropped from `1.686e-07` to `1.186e-07` (39 closer, 14 farther, 43 tied).

Target coverage:
- **Linux x86-64, GCC 16.2.1 (run):** CMake `RelWithDebInfo` with exceptions ON (`17/17` tests passed), exceptions OFF, and C++17. Standalone `l2_space_simd_test` also passed at `-O3`, `-mavx2 -mfma`, `-march=native`, `-DNO_MANUAL_VECTORIZATION`, `-fno-exceptions`, and ASan+UBSan (`-Wall -Wextra -Wpedantic -Werror`).
- **Linux x86-64, Clang 23.1.5 (run):** CMake `RelWithDebInfo` with ASan+UBSan. Standalone `l2_space_simd_test` passed at `-O3`, `-std=c++17`, `-mavx2 -mfma`, `-march=native`, and ASan+UBSan.
- **Linux aarch64, `zig c++` 0.17.1 + `qemu-aarch64-static` 11.1.3 (run, correctness only, no timing claims):** `l2_space_simd_test` passed under `-O3 -fno-fast-math` and `-ffp-contract=off`.
- **Windows MSVC and macOS:** not tested.

Reproduce:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build -j && ctest --test-dir build --output-on-failure
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++ -DENABLE_ASAN=ON -DENABLE_UBSAN=ON && cmake --build build-san -j && ctest --test-dir build-san -R l2_space_simd_test --output-on-failure
```

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

We proved separate x86-64 Rattle reference kernels (`hnswlib_l2sqr_base` and 4-way AVX2+FMA `f32x8` `hnswlib_l2sqr_opt`) with 0 axioms. The proofs establish exact rational equivalence over Q with sequential squared L2 distance, zero self-distance, symmetry, and tighter per-step FMA rounding bounds than unfused multiply-add. The proof workspace stays on a separate local `rattle-opt` branch (not published here) and is checked with `bazel test @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...`.
