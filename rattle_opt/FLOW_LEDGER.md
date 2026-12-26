# Flow Ledger: `nmslib/hnswlib` (`hnswlib/space_l2.h`)

## Environment & Baseline Provenance

- **Host CPU:** AMD Ryzen 9 7900X3D 12-Core Processor (Zen 4; SSE4.2, AVX, AVX2, FMA, AVX-512F/DQ/BW/VL)
- **OS:** Linux x86-64
- **Compilers:** GCC `16.2.1 20260810`, Clang `23.1.5`, Zig `0.17.1` (`zig c++`), `qemu-aarch64-static` `11.1.3`
- **Upstream base branch:** `upstream/develop` (`b3f1fcc`, includes `v0.10.0-rc.2` `ca42672` plus `CONTRIBUTING.md` and `HNSWLIB_TARGET_AVX`/`HNSWLIB_TARGET_AVX512` runtime SIMD dispatch)
- **License audit:** Root `LICENSE` is `Apache-2.0`; `hnswlib/space_l2.h` has no copyleft headers; permissive repo.
- **PR rules (`CONTRIBUTING.md` & `README.md`):**
  1. Effective license: `Apache-2.0` (root and all touched files); `rattle-opt` has no copyleft restriction.
  2. AI policy: None stated (include standard AI disclosure).
  3. Issue-first policy: None required.
  4. Base branch & template: `develop` (no PR template in `.github/`).
  5. Required checks: CMake `ctest` with `HNSWLIB_ENABLE_EXCEPTIONS` ON & OFF, ASan+UBSan, GCC & Clang, C++11 & C++17, zero external dependencies.
  6. Open/recent PRs: PR #657 (ARM NEON in `space_l2.h` — disjoint), PRs #715/#668/#665/#638 (`space_ip.h` — untouched), PR #680 (`hnswlib.h` — untouched, already merged to `develop`), PR #683 (load/save — disjoint).

## Step 1: Baseline Audit & `dsp_core` Reuse

- **Pre-existing test observation:** Scout reported `#13 no_exceptions_api_test` aborting on `upstream/master` (`ca42672`) under Release build (`15/16` passed). Direct compilation on `upstream/develop` (`b3f1fcc`) with `g++ -O3 -std=c++11` passed (`no_exceptions_api_test: PASSED`); full CMake `RelWithDebInfo` baseline `ctest` results recorded below.
- **`jev_proof_match.py` check:** Invoked on `hnswlib/space_l2.h`; exited with `failed to locate body for pub fn load_f64x4` in `$RATTLE_DSP/proofs/dsp_core/src/lib.rt`. Per workflow rules, inspected `$RATTLE_DSP/proofs/dsp_core/` directly.
- **`dsp_core` primitives selected for reuse (0 duplicates):**
  - `base`: `dsp_core::{sub32, mul32, add32, fir_mac32}`
  - `opt`: `dsp_core::{sub32, add32, fir_mac_fma32, load_f32x8, fir_mac_fma_f32x8}`, specs/lemmas `dsp_core::specs::Dot::{dot_seq_q, dot_lane4_q, fir_mac_fma32}`, `dsp_core::specs::Lemmas::DotAlgebra::{dot_4way_assoc_q, dot_4way_eq_seq_q}`, and Regime C `dsp_core::specs::Lemmas::{Near, Estimate, ErrorFloats, ErrorLinear}`.

## Step 2 & 3: Rattle Proofs & Direct C++ FFI (Pending)

- _To be populated after `bazel test`, `bazel build`, planted-bug check, `dup_scan.py`, `objdump -d`, and C++ FFI parity/benchmark runs._

## Step 4: Native C++ Backport & Multi-Target Verification (Pending)

- _To be populated after native C++ implementation, unit test, planted-bug checks, GCC/Clang/Sanitizer/QEMU-aarch64/stack-usage/cost/pinned-CPU-0 benchmark runs._
