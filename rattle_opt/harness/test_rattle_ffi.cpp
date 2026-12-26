// Direct C++ FFI parity test: hnswlib L2Space / L2Sqr vs proved Rattle kernels
// (hnswlib_rattle_l2sqr_base and hnswlib_rattle_l2sqr_opt) + exact double reference.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "hnswlib_rattle.h"

namespace {

static uint32_t float_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_unit_f32(uint64_t &state) {
    uint32_t r = static_cast<uint32_t>(splitmix64(state) >> 40);
    return (static_cast<float>(r) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

static double exact_l2sqr_f64(const float *a, const float *b, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

static int64_t ulp_diff_f32(float a, float b) {
    if (a == b) return 0;
    uint32_t ua = float_bits(a);
    uint32_t ub = float_bits(b);
    int64_t ia = (ua & 0x80000000U) ? -static_cast<int64_t>(ua & 0x7fffffffU) : static_cast<int64_t>(ua);
    int64_t ib = (ub & 0x80000000U) ? -static_cast<int64_t>(ub & 0x7fffffffU) : static_cast<int64_t>(ub);
    int64_t d = ia - ib;
    return d < 0 ? -d : d;
}

}  // namespace

int main() {
    uint64_t rng = 0x123456789abcdef0ULL;
    size_t base_mismatches = 0;
    double max_rel_opt = 0.0;
    double max_rel_hnsw = 0.0;
    int64_t max_ulp_opt_vs_ref = 0;
    int64_t max_ulp_hnsw_vs_ref = 0;
    size_t opt_closer = 0;
    size_t opt_farther = 0;
    size_t opt_tied = 0;
    size_t total_cases = 0;

    // 1. Exhaustive dimensions 0..=256 plus representative dims up to 1536
    std::vector<size_t> dims;
    for (size_t d = 0; d <= 256; ++d) dims.push_back(d);
    const size_t extra_dims[] = {
        257, 271, 272, 287, 288, 300, 319, 320, 384, 511, 512, 513,
        639, 640, 767, 768, 769, 1000, 1023, 1024, 1025, 1535, 1536
    };
    for (size_t d : extra_dims) dims.push_back(d);

    for (size_t d : dims) {
        // Unaligned +1 float offset to verify unaligned loads
        std::vector<float> a_buf(d + 2, 0.0f);
        std::vector<float> b_buf(d + 2, 0.0f);
        float *a = a_buf.data() + 1;
        float *b = b_buf.data() + 1;
        for (size_t i = 0; i < d; ++i) {
            a[i] = rand_unit_f32(rng);
            b[i] = rand_unit_f32(rng);
        }

        float c_scalar = hnswlib::L2Sqr(a, b, &d);
        float r_base = hnswlib_rattle_l2sqr_base(a, d, b, d, d);
        float r_opt = hnswlib_rattle_l2sqr_opt(a, d, b, d, d);
        double ref = exact_l2sqr_f64(a, b, d);
        float ref_f32 = static_cast<float>(ref);

        if (float_bits(c_scalar) != float_bits(r_base)) {
            std::fprintf(stderr, "FAIL base parity at dim=%zu: L2Sqr=0x%08x rattle_base=0x%08x\n",
                         d, float_bits(c_scalar), float_bits(r_base));
            ++base_mismatches;
        }

        if (!std::isfinite(r_opt)) {
            std::fprintf(stderr, "FAIL non-finite rattle_opt at dim=%zu\n", d);
            return 1;
        }

        double err_opt = std::fabs(static_cast<double>(r_opt) - ref);
        double err_scalar = std::fabs(static_cast<double>(c_scalar) - ref);
        double rel_opt = (ref > 0.0) ? (err_opt / ref) : err_opt;
        if (rel_opt > max_rel_opt) max_rel_opt = rel_opt;
        int64_t u_opt = ulp_diff_f32(r_opt, ref_f32);
        if (u_opt > max_ulp_opt_vs_ref) max_ulp_opt_vs_ref = u_opt;

        if (err_opt < err_scalar) ++opt_closer;
        else if (err_opt > err_scalar) ++opt_farther;
        else ++opt_tied;

        if (d > 0) {
            hnswlib::L2Space space(d);
            auto dist_fn = space.get_dist_func();
            float c_space = dist_fn(a, b, space.get_dist_func_param());
            double err_hnsw = std::fabs(static_cast<double>(c_space) - ref);
            double rel_hnsw = (ref > 0.0) ? (err_hnsw / ref) : err_hnsw;
            if (rel_hnsw > max_rel_hnsw) max_rel_hnsw = rel_hnsw;
            int64_t u_hnsw = ulp_diff_f32(c_space, ref_f32);
            if (u_hnsw > max_ulp_hnsw_vs_ref) max_ulp_hnsw_vs_ref = u_hnsw;
            if (rel_hnsw > 1e-5) {
                std::fprintf(stderr, "FAIL L2Space rel_err=%.3e at dim=%zu\n", rel_hnsw, d);
                return 1;
            }
        }

        if (rel_opt > 1e-5) {
            std::fprintf(stderr, "FAIL rattle_opt rel_err=%.3e at dim=%zu\n", rel_opt, d);
            return 1;
        }
        ++total_cases;
    }

    // 2. Edge cases: zeros, identical vectors, cancellation, large/small magnitudes
    {
        const size_t d = 1536;
        std::vector<float> z(d, 0.0f);
        std::vector<float> v(d, 3.25f);
        std::vector<float> neg_v(d, -3.25f);
        if (hnswlib_rattle_l2sqr_base(z.data(), d, z.data(), d, d) != 0.0f ||
            hnswlib_rattle_l2sqr_opt(z.data(), d, z.data(), d, d) != 0.0f ||
            hnswlib_rattle_l2sqr_opt(v.data(), d, v.data(), d, d) != 0.0f) {
            std::fprintf(stderr, "FAIL zero/identical edge case\n");
            return 1;
        }
        // (3.25 - (-3.25))^2 * 1536 = 42.25 * 1536 = 64896.0 (exact in binary32)
        float opp_base = hnswlib_rattle_l2sqr_base(v.data(), d, neg_v.data(), d, d);
        float opp_opt = hnswlib_rattle_l2sqr_opt(v.data(), d, neg_v.data(), d, d);
        if (opp_base != 64896.0f || opp_opt != 64896.0f) {
            std::fprintf(stderr, "FAIL opposite-sign exact case: base=%f opt=%f\n", opp_base, opp_opt);
            return 1;
        }
    }

    if (base_mismatches != 0) {
        std::fprintf(stderr, "FAIL: %zu scalar base mismatches\n", base_mismatches);
        return 1;
    }

    std::printf(
        "PASS rattle FFI parity: %zu dims (0..1536), base_vs_L2Sqr=0 ULP (0 mismatches), "
        "rattle_opt max_rel=%.3e (max_ulp_vs_f64=%lld; closer=%zu farther=%zu tied=%zu vs L2Sqr), "
        "L2Space max_rel=%.3e (max_ulp_vs_f64=%lld)\n",
        total_cases, max_rel_opt, static_cast<long long>(max_ulp_opt_vs_ref),
        opt_closer, opt_farther, opt_tied, max_rel_hnsw, static_cast<long long>(max_ulp_hnsw_vs_ref));
    return 0;
}
