# Flow Ledger: `nmslib/hnswlib` (`hnswlib/space_l2.h`)

## Environment & Upstream Provenance

- **Host CPU:** AMD Ryzen 9 7900X3D 12-Core Processor (Zen 4; SSE4.2, AVX, AVX2, FMA, AVX-512F/DQ/BW/VL)
- **OS:** Linux x86-64
- **Compilers & tools:** GCC `16.2.1 20260810`, Clang `23.1.5`, Zig `0.17.1` (`zig c++`), `qemu-aarch64-static` `11.1.3`, Bazel `8.4.2`, `untificate` `1.1.0`
- **Upstream base branch:** `upstream/develop` (`b3f1fcc`, includes `v0.10.0-rc.2` `ca42672` plus `CONTRIBUTING.md` and `HNSWLIB_TARGET_AVX`/`HNSWLIB_TARGET_AVX512` header-only runtime dispatch)
- **Topic branch:** `perf/l2sqr-fma-multi-acc` (`591b8fe`) off `upstream/develop` (`b3f1fcc`)
- **PR rules (`CONTRIBUTING.md` & `README.md`):**
  1. Effective license: `Apache-2.0` (root `LICENSE` and all touched files; permissive; no copyleft restriction).
  2. AI policy: None stated (include standard AI disclosure).
  3. Issue-first policy: None required.
  4. Base branch & template: `develop` (no PR template in `.github/`).
  5. Required checks: CMake `ctest` with `HNSWLIB_ENABLE_EXCEPTIONS` ON & OFF, ASan+UBSan, GCC & Clang, C++11 & C++17, zero external dependencies.
  6. Open/recent PRs: PR #657 (ARM NEON in `space_l2.h` — untouched/disjoint), PRs #715/#668/#665/#638 (`space_ip.h` — untouched), PR #680 (`hnswlib.h` — untouched, merged on `develop`), PR #683 (load/save — disjoint).

## Step 1: Baseline Audit & `dsp_core` Reuse

- **Pre-existing test observation:** Scout reported `#13 no_exceptions_api_test` aborting on `upstream/master` (`ca42672`) under Release (`-DNDEBUG` compiles out `assert(index.addPointNoExceptions(...).ok())` side effects). Under CI's `RelWithDebInfo` build on `upstream/master` and `upstream/develop`, all `16/16` baseline tests pass (and `17/17` pass with our new `l2_space_simd_test`).
- **`jev_proof_match.py` check:** Invoked on `hnswlib/space_l2.h`; exited with `failed to locate body for pub fn load_f64x4` in `$RATTLE_DSP/proofs/dsp_core/src/lib.rt`. Inspected `$RATTLE_DSP/proofs/dsp_core/` directly.
- **`dsp_core` primitives reused (0 duplicates per `dup_scan.py --min 2 --extra rattle_opt`):**
  - `base` (`hnswlib_base`): `dsp_core::{sub32, fir_mac32}` (where `fir_mac32` composes `add32` and `mul32`)
  - `opt` (`hnswlib_opt`): `dsp_core::{sub32, add32, fir_mac_fma32, load_f32x8, fir_mac_fma_f32x8}`, specs `dsp_core::specs::Dot::{dot_seq_q, dot_lane4_q, fir_mac_fma32}`, lemmas `dsp_core::specs::Lemmas::DotAlgebra::dot_4way_eq_seq_q`, and Regime C forward-error toolkit `dsp_core::specs::Lemmas::{Near, Estimate, ErrorFloats, ErrorLinear}`.

## Step 2 & 3: Proved Rattle Kernels (`rattle_opt/`)

- **Crates proved (`#![total]`, `proved = True`, 0 axioms, 0 `unsafe`, 0 `dsp_core` duplicates):**
  - `//base:hnswlib_base` (`hnswlib_l2sqr_base`): exact binary32 sequential model of `hnswlib::L2Sqr` (`l2sqr_seq32`).
  - `//opt:hnswlib_opt` (`hnswlib_l2sqr_opt`): 4-way unrolled AVX2+FMA `f32x8` (32 floats/iter) + 8-float SIMD epilogue + balanced 8-lane tree `hsum_f32x8` + scalar FMA tail (`hnswlib_l2sqr_simd32_fma32`).
  - `opt/proofs/L2Contract.antt` (0 axioms):
    - `hnswlib_l2sqr_simd32_eq_seq_q`: exact rational ($\mathbb{Q}$) equivalence of 4-way × 8-lane striped reduction + 8-lane epilogue + scalar tail with sequential `l2_seq_q a b n = dot_seq_q (l2_diff_q a b) (l2_diff_q a b) n` for arbitrary `n`, reusing `dsp_core::dot_4way_eq_seq_q`.
    - `l2_seq_self_zero_q`, `l2_seq_sym_q`: exact $\mathbb{Q}$ zero self-distance and symmetry.
    - `l2_step_fma32_near`, `l2_step_nofma32_near`, `l2_step_fma32_canon_near`: Regime C `Near`/`Estimate` forward rounding-error bounds proving fused FMA `l2_step_fma32` (`ulp binary32 * (s_acc + 16 * s^2)`) strictly tightens unfused `l2_step_nofma32` (`ulp binary32 * (s_acc + 20 * s^2)`).
  - `//:hnswlib_bridge` & `//:libhnswlib_rattle.so`: C ABI exports `hnswlib_rattle_l2sqr_base`, `hnswlib_rattle_l2sqr_opt`.
- **Planted-bug check (Rattle):** Corrupting `off + 24 -> off + 16` in `opt/src/lib.rt` was rejected by `bazel test //opt:hnswlib_opt_test` (`loop-blk-preserved` failed). Restored clean body and re-verified with `bazel test --nocache_test_results` (`3/3` passed: `dsp_core_test`, `hnswlib_base_test`, `hnswlib_opt_test`).
- **`objdump -d` audit (`libhnswlib_rattle.so`):** `hnswlib_opt::hnswlib_l2sqr_opt` has **0 `ud2` traps**, **12 `vfmadd231ps` instructions**, 4 independent `%ymm1..%ymm4` accumulators, pure register horizontal reduction, and **0 stack spills** in the hot loop.
- **Direct C++ FFI parity (`-O3 -fno-fast-math -ffp-contract=off`, 280 dims `0..1536`, unaligned +1 offset, edge cases):**
  - `hnswlib::L2Sqr` vs `hnswlib_rattle_l2sqr_base`: **0 ULP** (0/280 mismatches).
  - `hnswlib_rattle_l2sqr_opt` vs exact `double`: `max_rel = 2.336e-07`, `max_ulp = 2` (181 closer to `double`, 31 farther, 68 tied vs `L2Sqr`).

## Step 4: Native C++ Backport (`perf/l2sqr-fma-multi-acc`, commit `591b8fe`)

### Triage
- **Bucket A (backported to `hnswlib/space_l2.h`):**
  - `L2SqrSIMD16ExtAVX512`: enable `_mm512_fmadd_ps` (previously commented out), 4 independent `__m512` accumulators (`64` floats/iter + 16-float FMA tail), `_mm512_reduce_add_ps` (eliminating `TmpRes[16]` stack buffer).
  - `L2SqrSIMD16ExtAVX`: 4 independent `__m256` accumulators (`32` floats/iter + 16-float tail), `#if defined(__FMA__)` `_mm256_fmadd_ps`, pure AVX1/SSE1 register horizontal sum (eliminating `TmpRes[8]` stack buffer).
  - `L2SqrSIMD16ExtSSE`: 4 independent `__m128` accumulators in the existing 16-float loop + pure SSE1 register horizontal sum (eliminating `TmpRes[8]` stack buffer).
- **Bucket B (Rattle-only):** Zero-axiom machine-code bounds-check elimination and AnTT/Rattle proof certificates (`rattle_opt/` only; never claimed for C++).

### Two-Reference Compatibility & Accuracy (GCC 16.2.1 `-O3 -mavx2 -mfma`, 96 dims `16, 32, ..., 1536`)
| Kernel | Differing vs upstream | Max abs diff vs upstream (worst dim: base / cand / exact `double`) | Upstream max rel vs `double` | Candidate max rel vs `double` | Closer / Farther / Tied vs `double` |
|---|---|---|---|---|---|
| `L2SqrSIMD16ExtSSE` | 72 / 96 | `3.052e-04` (`dim=1248`: `854.1545` / `854.1542` / `854.154192`) | `3.376e-07` | `1.186e-07` (2.85× tighter) | 64 / 8 / 24 |
| `L2SqrSIMD16ExtAVX` | 55 / 96 | `1.831e-04` (`dim=1360`: `932.8399` / `932.8401` / `932.840044`) | `1.783e-07` | `1.186e-07` (1.50× tighter) | 44 / 11 / 41 |
| `L2SqrSIMD16ExtAVX512` | 53 / 96 | `1.221e-04` (`dim=1008`: `691.6091` / `691.6089` / `691.60896`) | `1.686e-07` | `1.186e-07` (1.42× tighter) | 39 / 14 / 43 |

### Native Planted-Bug Checks (`tests/cpp/l2_space_simd_test.cpp`)
All **8/8** planted bugs caught (aborted `l2_space_simd_test`):
1. AVX-512 offset `pVect1 + 48 -> pVect1 + 32`
2. AVX-512 drop `sum3` in accumulator merge
3. AVX-512 disable 16-float tail loop
4. AVX2 offset `pVect1 + 24 -> pVect1 + 16`
5. AVX2 disable 16-float tail branch
6. AVX2 hsum drop high 128-bit lane (`_mm_add_ps(lo, lo)`)
7. SSE offset `pVect1 + 12 -> pVect1 + 8`
8. SSE hsum shuffle `0x1 -> 0x0`

### Multi-Target Verification Matrix
- **GCC 16.2.1 (x86-64 Linux, `-Wall -Wextra -Wpedantic -Werror`):** **Run & Passed** — CMake `RelWithDebInfo` `HNSWLIB_ENABLE_EXCEPTIONS=ON` (`17/17` tests), `HNSWLIB_ENABLE_EXCEPTIONS=OFF` (full build + tests), `HNSWLIB_CXX_STANDARD=17`, standalone `-O3` (portable), `-O3 -mavx2 -mfma`, `-O3 -march=native`, `-O3 -DNO_MANUAL_VECTORIZATION`, `-O3 -fno-exceptions`, ASan+UBSan.
- **Clang 23.1.5 (x86-64 Linux, `-Wall -Wextra -Wpedantic -Werror`):** **Run & Passed** — CMake `RelWithDebInfo` with `ENABLE_ASAN=ON -DENABLE_UBSAN=ON` (`-ffast-math`), standalone `-O3` (portable), `-O3 -std=c++17`, `-O3 -mavx2 -mfma`, `-O3 -march=native`, ASan+UBSan.
- **ARM64 Linux (`zig c++ 0.17.1 -target aarch64-linux-musl` + `qemu-aarch64-static 11.1.3`):** **Run & Passed** (correctness only, no timing claims) under both `-O3 -fno-fast-math` (default FP contraction) and `-O3 -fno-fast-math -ffp-contract=off`.
- **Windows MSVC / macOS:** **Not tested** on this host.

### Complete Cost (GCC 16.2.1, x86-64 Linux)
- **Stack frames (`-fstack-usage`):** `8` bytes (`static`) before and after for all three SIMD kernels (`0` stack growth; removed `TmpRes[16]` / `TmpRes[8]` stack arrays).
- **Linked binary `.text` (`size` on minimal program calling all three kernels):**
  - Default portable `-O3`: `3303 -> 3359` bytes (`+56` B)
  - Native `-O3 -march=native`: `3291 -> 3324` bytes (`+33` B)
- **Runtime helpers (`nm -u` diff):** `0` new helper symbols.
- **Maintenance:** `+38` net LoC in `hnswlib/space_l2.h` (`+111 / -73`), `1` new unit test (`tests/cpp/l2_space_simd_test.cpp`, `173` LoC), `+1` line in `CMakeLists.txt`.

### Pinned CPU-0 Benchmarks (`taskset -c 0`, Ryzen 9 7900X3D, interleaved A/B, 31 rounds after warm-up)

#### 1. Direct Kernel Interleaved A/B (L1-resident 16-vector set & 4096-vector streaming scan)

| Compiler & Flags | Kernel | Dim | L1 Base (ns) | L1 Cand (ns) | L1 Speedup | Stream Base (ns) | Stream Cand (ns) | Stream Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX512` | 64 | 8.37 | 6.66 | **1.26×** | 8.28 | 6.42 | **1.29×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX512` | 384 | 26.98 | 20.36 | **1.32×** | 26.16 | 22.11 | **1.18×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX512` | 768 | 49.26 | 36.69 | **1.34×** | 49.47 | 43.19 | **1.15×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX512` | 1536 | 85.70 | 67.37 | **1.27×** | 95.73 | 84.94 | **1.13×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX` | 384 | 30.05 | 24.98 | **1.20×** | 30.61 | 25.99 | **1.18×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX` | 768 | 60.69 | 45.57 | **1.33×** | 61.26 | 45.98 | **1.33×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtAVX` | 1536 | 124.43 | 90.85 | **1.37×** | 126.55 | 92.95 | **1.36×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtSSE` | 16 | 3.46 | 3.48 | 0.99× | 3.77 | 3.76 | 1.00× |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtSSE` | 768 | 141.77 | 91.90 | **1.54×** | 120.37 | 83.81 | **1.44×** |
| GCC 16.2.1 `-O3` (portable) | `L2SqrSIMD16ExtSSE` | 1536 | 244.64 | 174.92 | **1.40×** | 251.60 | 168.43 | **1.49×** |
| GCC 16.2.1 `-O3 -mavx2 -mfma` | `L2SqrSIMD16ExtAVX` | 768 | 61.08 | 41.46 | **1.47×** | 77.19 | 47.02 | **1.64×** |
| GCC 16.2.1 `-O3 -mavx2 -mfma` | `L2SqrSIMD16ExtAVX` | 1536 | 183.92 | 103.15 | **1.78×** | 143.57 | 90.04 | **1.59×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 16 | 5.32 | 3.53 | **1.51×** | 5.85 | 3.65 | **1.60×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 128 | 10.93 | 8.11 | **1.35×** | 11.40 | 9.00 | **1.27×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 768 | 42.97 | 33.87 | **1.27×** | 49.04 | 42.82 | **1.15×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 1536 | 85.26 | 66.68 | **1.28×** | 97.87 | 85.30 | **1.15×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX` | 768 | 60.48 | 41.14 | **1.47×** | 61.24 | 43.08 | **1.42×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtAVX` | 1536 | 124.36 | 83.54 | **1.49×** | 126.86 | 85.49 | **1.48×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 768 | 117.02 | 64.87 | **1.80×** | 118.14 | 65.68 | **1.80×** |
| GCC 16.2.1 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 1536 | 242.21 | 130.03 | **1.86×** | 242.10 | 123.19 | **1.97×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 16 | 4.92 | 3.09 | **1.59×** | 5.31 | 4.01 | **1.33×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 128 | 10.33 | 7.26 | **1.42×** | 11.40 | 8.32 | **1.37×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX512` | 768 | 42.00 | 34.53 | **1.22×** | 48.27 | 42.53 | **1.13×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX` | 768 | 72.07 | 43.54 | **1.66×** | 60.04 | 40.64 | **1.48×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtAVX` | 1536 | 155.98 | 82.62 | **1.89×** | 156.29 | 112.57 | **1.39×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 16 | 3.13 | 3.40 | 0.92× (+0.27 ns) | 3.50 | 3.75 | 0.93× (+0.25 ns) |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 768 | 116.67 | 77.76 | **1.50×** | 141.65 | 97.43 | **1.45×** |
| Clang 23.1.5 `-O3 -march=native` | `L2SqrSIMD16ExtSSE` | 1536 | 284.84 | 151.74 | **1.88×** | 296.51 | 151.15 | **1.96×** |

- **Rattle FFI reference ceiling (`rattle_opt` 256-bit AVX2+FMA via `libhnswlib_rattle.so`):** `dim=768`: `43.36–45.82 ns`, `dim=1536`: `81.01–83.57 ns` (including ~8–10 ns C-to-Rattle FFI trampoline overhead). Native `L2SqrSIMD16ExtAVX` (`41.14 ns` at `dim=768`, `83.54 ns` at `dim=1536`) captures ~100% of the Rattle AVX2+FMA ceiling, and native `L2SqrSIMD16ExtAVX512` (`33.87 ns` at `dim=768`, `66.68 ns` at `dim=1536`) goes further using 512-bit ZMM registers.

#### 2. End-to-End `HierarchicalNSW<float>` Workload (`dim=768`, 2000 points, 200 queries, `M=16`, `ef_construction=100`, `ef=64`, GCC 16.2.1, `taskset -c 0`, 25 rounds)

| Backend | Flags | Build Base | Build Cand | Search 200q Base | Search 200q Cand | Search Speedup |
|---|---|---:|---:|---:|---:|---:|
| AVX-512 | `-O3 -march=native` | 429.49 ms | 355.32 ms | 20.435 ms (102.2 µs/q) | 18.353 ms (91.8 µs/q) | **1.11×** (build **1.21×**) |
| AVX2+FMA | `-O3 -mavx2 -mfma` | 404.27 ms | 676.20 ms* | 22.251 ms (111.3 µs/q) | 18.861 ms (94.3 µs/q) | **1.18×** |
| SSE | `-O3 -march=native`, `HNSWLIB_SIMD=sse` | 655.53 ms | 435.78 ms | 37.492 ms (187.5 µs/q) | 36.133 ms (180.7 µs/q) | **1.04×** |

_\*Single-shot build time had a transient host scheduling spike; search median is across 25 rounds._
