# Target Sheet: `nmslib/hnswlib` (`hnswlib/space_l2.h`)

## 1. Repository & Upstream Policy

- **Upstream repository:** `https://github.com/nmslib/hnswlib`
- **Fork repository:** `https://github.com/offlineartisan/hnswlib`
- **Root license:** `Apache-2.0` (`LICENSE`, verified in repo root; no copyleft files or optional GPL flags).
- **Per-file license headers:** `hnswlib/space_l2.h` and `hnswlib/hnswlib.h` have no per-file override headers and inherit the root `Apache-2.0` license.
- **Copyleft boundary:** None (`Apache-2.0` permissive throughout; `rattle-opt` is permissive and clean).
- **PR base branch:** **`develop`** (verified against `upstream/develop` `b3f1fcc`, `README.md` line 284, and `CONTRIBUTING.md`: *"GitHub's default base is `master`. PRs must target `develop`."* `upstream/develop` contains `v0.10.0-rc.2` plus subsequent SIMD dispatch and contributing updates).
- **Topic branch:** `perf/l2sqr-fma-multi-acc` off `upstream/develop` (`b3f1fcc`).
- **AI policy:** None stated in `README.md`, `CONTRIBUTING.md`, or `.github/`. Always include standard AI disclosure in PR description.
- **Issue-first policy:** None required (`CONTRIBUTING.md` invites direct PRs against `develop`).
- **Formatter:** No `.clang-format` config in repo; match existing 4-space indentation, K&R braces, `static float` return on separate line, `const void *pVect1v` parameter style, and `#if defined(...)` guards in `hnswlib/space_l2.h`.
- **Compiler warning gates:** CMake enables `-Wall -Wextra -Wpedantic -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare` (and `-Wno-unused-variable -Wno-unused-but-set-variable` in Release/MinSizeRel).
- **Sanitizer presets:** `-DENABLE_ASAN=ON -DENABLE_UBSAN=ON` (used in `.github/workflows/build.yml` and `test_all_build_types.sh`); also `-DHNSWLIB_ENABLE_EXCEPTIONS=ON` and `OFF`, and C++11 (`default`) + C++17 (`-DHNSWLIB_CXX_STANDARD=17`).
- **Pre-existing test note:** On `upstream/master` (`ca42672`), the scout recorded `#13 no_exceptions_api_test` aborting under CMake Release/GCC (`15/16` passed); verified on `upstream/develop` (`b3f1fcc`) in our ledger below.
- **Coding conventions (`hnswlib/space_l2.h`):**
  - Header-only C++11 (`#pragma once`), zero external dependencies.
  - Distance function signature: `static float Fn(const void *pVect1v, const void *pVect2v, const void *qty_ptr)`.
  - SIMD target attributes from `hnswlib/hnswlib.h`: `HNSWLIB_AVX512_FUNCS` / `HNSWLIB_TARGET_AVX512` (`__attribute__((target("avx512f")))` when `USE_AVX512` is not set), `HNSWLIB_AVX_FUNCS` / `HNSWLIB_TARGET_AVX` (`__attribute__((target("avx")))` when `USE_AVX` is not set), and `USE_SSE`.
  - Keep ARM NEON and `hnswlib/space_ip.h` completely untouched.
- **Work in flight (open & recently merged PRs touching target or sibling files):**
  - **PR #657 (OPEN, base `develop`):** *"Added the NEON implementation for distance calculation and added the corresponding UT test."* Touches `hnswlib/space_l2.h` (ARM NEON only) and `hnswlib/space_ip.h`. Our x86 SSE/AVX/AVX-512 edits are strictly disjoint from NEON.
  - **PRs #715, #668, #665, #638 (OPEN):** Touch `hnswlib/space_ip.h`. Avoided completely.
  - **PR #680 (OPEN):** Touches `hnswlib/hnswlib.h` (already incorporated on `upstream/develop` via `cc4b74e`). Avoided completely; we do not modify `hnswlib/hnswlib.h`.
  - **PR #683 (OPEN):** Refactors no-exceptions load/save. Disjoint.
  - **Recent `upstream/develop` commits (`8b85e75`, `cc4b74e`):** Added header-only `HNSWLIB_TARGET_AVX` / `HNSWLIB_TARGET_AVX512` runtime dispatch and `select_l2_wide_kernel()` in `hnswlib/space_l2.h`. Our patch builds cleanly on top of this dispatch.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend (`L2Space`, `dim >= 16`) | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| CMake C++ default (`RelWithDebInfo` / `Release`) | `L2SqrSIMD16ExtAVX512` (`-march=native` on AVX-512 CPU) | GCC 16.2.1 / Clang 23.1.5, x86-64 | GCC `-Ofast` (`fast`), Clang `-O3 -ffast-math` | Minimal (leaf function, ≤ 64 B) | **Run** (native x86-64 Linux) |
| Portable x86-64 (`-O3`, no `-march=native`, Python wheels w/ `HNSWLIB_NO_NATIVE=1`) | Runtime dispatch via `select_l2_wide_kernel()` → `L2SqrSIMD16ExtAVX512` / `L2SqrSIMD16ExtAVX` / `L2SqrSIMD16ExtSSE` (`HNSWLIB_SIMD=sse`) | GCC 16.2.1 / Clang 23.1.5, x86-64 | GCC `-O3` (`fast` on FMA targets, off on SSE2/AVX1), Clang (`on`) | Leaf function (≤ 64 B) | **Run** (native x86-64 Linux) |
| AVX2+FMA x86-64 (`-O3 -mavx2 -mfma`, `HNSWLIB_SIMD=avx`) | `L2SqrSIMD16ExtAVX` with `#ifdef __FMA__` `_mm256_fmadd_ps` | GCC 16.2.1 / Clang 23.1.5, x86-64 | FMA explicit (`_mm256_fmadd_ps`) | Leaf function (≤ 64 B) | **Run** (native x86-64 Linux) |
| SSE-only x86-64 (`-O3 -mno-avx`, or `HNSWLIB_SIMD=sse`) | `L2SqrSIMD16ExtSSE` (4-way `__m128` accumulators + register hsum) | GCC 16.2.1 / Clang 23.1.5, x86-64 | Off (no FMA in SSE) | Leaf function (≤ 64 B) | **Run** (native x86-64 Linux) |
| Scalar fallback (`-DNO_MANUAL_VECTORIZATION`) | `L2Sqr` | GCC 16.2.1 / Clang 23.1.5, x86-64 | Compiler default | Leaf function (≤ 32 B) | **Run** (native x86-64 Linux) |
| ARM64 Linux (`aarch64-linux-musl`, `-O3` & `-O3 -ffp-contract=off`) | `L2Sqr` (scalar; NEON untouched) | `zig c++` 0.17.1 (Clang/LLVM), aarch64 | On by default; also tested `-ffp-contract=off` | Leaf function | **Run** (emulated via `qemu-aarch64-static`; correctness only, no timing claims) |
| Windows MSVC / macOS x86-64 & Apple Silicon | MSVC: compile-time `USE_SSE`/`USE_AVX`/`USE_AVX512`; Apple Silicon: `L2Sqr` | MSVC / Apple Clang | MSVC `/fp:precise`; Apple Clang `on` | Leaf function | **Not tested** (no Windows/macOS host attached in this sub-agent run) |

## 3. Configuration Options

| Option / Macro | Default | Effect on output | Effect on speed or memory | Upstream tests that build it |
|---|---|---|---|---|
| `NO_MANUAL_VECTORIZATION` | Unset | Forces scalar `L2Sqr` (sequential binary32 sum) | Disables SSE/AVX/AVX-512 kernels | Manual / non-x86 builds |
| `HNSWLIB_SIMD` (runtime env var on `develop`) | Unset (auto CPUID) | Selects `sse`, `avx`, or `avx512` wide kernel (reordering changes FP32 rounding by a few ULPs) | Switches between SSE / AVX / AVX-512 width | `tests/python/bindings_test_simd.py` |
| `HNSWLIB_ENABLE_EXCEPTIONS` | `ON` | None on `L2Space` math | Code size / EH tables | CI matrix (`ON` and `OFF`) |
| `HNSWLIB_CXX_STANDARD` | `11` | None | Dialect compatibility | CI matrix (`11` and `17`) |
| `ENABLE_ASAN` / `ENABLE_UBSAN` | `OFF` | None (also sets `HNSWLIB_USE_PREFETCH=0`) | Sanitizer overhead | CI matrix (`no_sanitizers` and `asan_ubsan`) |
| `HNSWLIB_NO_NATIVE` (Python `setup.py`) | Unset | None (relies on runtime dispatch) | Disables `-march=native` in Python wheel build | Portable wheel builds |

**Default configuration (tested & benchmarked first):**
- Portable x86-64 `-O3` (runtime dispatch across AVX-512, AVX, SSE via `HNSWLIB_SIMD`) and CMake default (`-march=native` GCC/Clang).

## 4. Shipped-Build Impact Truth Table

| Target / Build | Executes modified `hnswlib/space_l2.h` kernels? | Notes |
|---|---|---|
| x86-64 AVX-512 builds (`-march=native` or portable `-O3` on AVX-512 CPU) | **Yes** (`L2SqrSIMD16ExtAVX512` for `dim >= 16` where `dim % 16 == 0` or `dim % 4 != 0`) | Enables `_mm512_fmadd_ps`, 4-way `__m512` accumulators, `_mm512_reduce_add_ps` |
| x86-64 AVX / AVX2+FMA builds (`-mavx2 -mfma`, or portable `-O3` on AVX/AVX2 CPU) | **Yes** (`L2SqrSIMD16ExtAVX`) | 4-way `__m256` accumulators + `#ifdef __FMA__` `_mm256_fmadd_ps` + register hsum |
| x86-64 SSE-only builds (`-O3 -mno-avx`, `HNSWLIB_SIMD=sse`, or MSVC default x64) | **Yes** (`L2SqrSIMD16ExtSSE`) | 4-way `__m128` accumulators + pure-SSE register hsum (eliminates `TmpRes` spill) |
| `dim < 16` or `dim % 16 != 0 && dim % 4 == 0` (`L2SqrSIMD4Ext` / `L2Sqr`) | **No** (unchanged) | Dispatched to `L2SqrSIMD4Ext` / `L2SqrSIMD4ExtResiduals` / `L2Sqr` |
| `InnerProductSpace` (`space_ip.h`), `L2SpaceI` (uint8), ARM64 / non-x86 | **No** (bypassed / untouched) | Out of scope to avoid PR conflicts (`#657`, `#715`, `#668`, `#665`, `#638`) |

## 5. Numerical & Cross-Backend API Contract

- **Operation:** Squared L2 distance $d(\mathbf{a}, \mathbf{b}) = \sum_{i=0}^{n-1} (a_i - b_i)^2$ in IEEE-754 `binary32` (`float`).
- **Precision Regime:** **Regime C** (algebraic equivalence over $\mathbb{Q}$ + IEEE-754 `IsFinite`/`NotNan` + forward rounding error bound via `Near`/`Estimate`).
  - Both 4-way multi-accumulator reassociation and FMA (`_mm512_fmadd_ps`, `_mm256_fmadd_ps`) intentionally change the floating-point rounding order relative to the sequential single-accumulator unfused loop (and reduce rounding error by eliminating intermediate product rounding and reducing summation tree depth from $O(n)$ to $O(n/k + \log k)$).
- **Two references:**
  1. **Compatibility reference (previous implementation):** Unmodified upstream `L2SqrSIMD16ExtAVX512` / `L2SqrSIMD16ExtAVX` / `L2SqrSIMD16ExtSSE` on identical deterministic inputs.
  2. **Independent accuracy reference:** Exact `double` (`binary64`, 53-bit significand vs 24-bit `float` inputs — exact for every `(double)a[i] - (double)b[i]` difference and exact for its 48-bit product `d*d`!) and Python `fractions.Fraction` ($\mathbb{Q}$) reference on edge cases.
- **Edge cases verified:** `dim ∈ 1..=1536` (covering every remainder `dim % 64 ∈ 0..63`, every `dim % 16 ∈ 0..15`, and all `L2Space` dispatch branches), zero vectors, identical vectors (exact `0.0f`), opposite-sign cancellation, alternating signs, large/small magnitudes, non-aligned addresses.

## 6. Stack Frame Budget

- **Baseline (`gcc -O3 -std=c++11 -fstack-usage` on `upstream/develop`):**
  - `L2SqrSIMD16ExtAVX512`: `8` bytes (`static`) — compiler elides `TmpRes[16]` only when inlined/optimized, though unoptimized/other builds allocate 64 B (`PORTABLE_ALIGN64 TmpRes[16]`).
  - `L2SqrSIMD16ExtAVX`: `8` bytes (`static`).
  - `L2SqrSIMD16ExtSSE`: `8` bytes (`static`).
- **Budget:** Leaf distance kernel called inside tight HNSW graph traversal loops (`searchBaseLayerST` / `searchKnn`). Must stay **≤ 64 bytes** (`WARN > 8 KB`, `HARD FAIL > 32 KB`). Removing `TmpRes[]` stack arrays guarantees zero local stack buffer usage.

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle-opt` branch only):** Proved `#![total]`, `proved = True`, **0 axioms** Rattle crates in `rattle_opt/base/` (scalar L2 squared distance reusing `dsp_core::{sub32, fir_mac32}`) and `rattle_opt/opt/` (4-way unrolled AVX2+FMA `f32x8` L2 squared distance reusing `dsp_core::{load_f32x8, fir_mac_fma_f32x8}`, plus exact rational equivalence over $\mathbb{Q}$ and Regime C forward-error bounds via `Near`/`Estimate`), compiled to `libhnswlib_rattle.so` and verified via direct C++ FFI parity and pinned CPU-0 benchmark harness.
- **Upstream C++ backport (`perf/l2sqr-fma-multi-acc` branch):** Clean, idiomatic, zero-Rattle C++11 SIMD optimization in `hnswlib/space_l2.h` + standalone unit test in `tests/cpp/l2_space_simd_test.cpp`. Note: Rattle proofs cover only the x86-64 Rattle kernels in `rattle_opt/`, never the C++ patch.
