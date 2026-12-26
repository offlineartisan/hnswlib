// Pinned CPU-0 multi-arm benchmark: hnswlib L2Space vs scalar L2Sqr vs Rattle FFI (base & opt).
// Measures >= 30 rounds after warm-up across representative HNSW dimensions (64, 128, 384, 768, 1536)
// for both L1-resident repeated pairs and streaming 4096-vector scan.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "hnswlib_rattle.h"

namespace {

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

template <typename Fn>
static double median_ns_per_call(Fn &&fn, size_t calls_per_round, int rounds) {
    // Warmup
    volatile float sink = 0.0f;
    for (int w = 0; w < 3; ++w) {
        sink = sink + fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(rounds));
    for (int r = 0; r < rounds; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        float acc = fn();
        auto t1 = std::chrono::steady_clock::now();
        sink = sink + acc;
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples.push_back(ns / static_cast<double>(calls_per_round));
    }
    (void)sink;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}  // namespace

int main(int argc, char **argv) {
    const char *label = (argc > 1) ? argv[1] : "hnswlib";
    const int rounds = 30;
    const size_t dims[] = {64, 128, 384, 768, 1536};
    uint64_t rng = 0xfeedfacecafebeefULL;

    std::printf("%-14s %5s %10s %10s %10s %10s %10s\n",
                "arm_label", "dim", "L2Space_ns", "L2Sqr_ns", "r_base_ns", "r_opt_ns", "stream_ns");

    for (size_t dim : dims) {
        // 1. L1-resident repeated query (4096 calls per round on 16 pairs)
        const size_t n_small = 16;
        const size_t reps_small = 2048;
        std::vector<float> q(dim);
        std::vector<float> db_small(n_small * dim);
        for (size_t i = 0; i < dim; ++i) q[i] = rand_unit_f32(rng);
        for (size_t i = 0; i < db_small.size(); ++i) db_small[i] = rand_unit_f32(rng);

        hnswlib::L2Space space(dim);
        auto dist_fn = space.get_dist_func();
        void *param = space.get_dist_func_param();

        const size_t calls_small = reps_small * n_small;

        double ns_space = median_ns_per_call([&]() {
            float acc = 0.0f;
            for (size_t r = 0; r < reps_small; ++r) {
                for (size_t j = 0; j < n_small; ++j) {
                    acc += dist_fn(q.data(), db_small.data() + j * dim, param);
                }
            }
            return acc;
        }, calls_small, rounds);

        double ns_scalar = median_ns_per_call([&]() {
            float acc = 0.0f;
            for (size_t r = 0; r < reps_small; ++r) {
                for (size_t j = 0; j < n_small; ++j) {
                    acc += hnswlib::L2Sqr(q.data(), db_small.data() + j * dim, &dim);
                }
            }
            return acc;
        }, calls_small, rounds);

        double ns_rbase = median_ns_per_call([&]() {
            float acc = 0.0f;
            for (size_t r = 0; r < reps_small; ++r) {
                for (size_t j = 0; j < n_small; ++j) {
                    acc += hnswlib_rattle_l2sqr_base(q.data(), dim, db_small.data() + j * dim, dim, dim);
                }
            }
            return acc;
        }, calls_small, rounds);

        double ns_ropt = median_ns_per_call([&]() {
            float acc = 0.0f;
            for (size_t r = 0; r < reps_small; ++r) {
                for (size_t j = 0; j < n_small; ++j) {
                    acc += hnswlib_rattle_l2sqr_opt(q.data(), dim, db_small.data() + j * dim, dim, dim);
                }
            }
            return acc;
        }, calls_small, rounds);

        // 2. Streaming scan across 4096 distinct database vectors
        const size_t n_stream = 4096;
        const size_t reps_stream = 8;
        std::vector<float> db_stream(n_stream * dim);
        for (size_t i = 0; i < db_stream.size(); ++i) db_stream[i] = rand_unit_f32(rng);
        double ns_stream = median_ns_per_call([&]() {
            float acc = 0.0f;
            for (size_t r = 0; r < reps_stream; ++r) {
                for (size_t j = 0; j < n_stream; ++j) {
                    acc += dist_fn(q.data(), db_stream.data() + j * dim, param);
                }
            }
            return acc;
        }, n_stream * reps_stream, rounds);

        std::printf("%-14s %5zu %10.2f %10.2f %10.2f %10.2f %10.2f\n",
                    label, dim, ns_space, ns_scalar, ns_rbase, ns_ropt, ns_stream);
    }
    return 0;
}
