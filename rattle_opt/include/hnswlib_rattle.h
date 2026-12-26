#ifndef HNSWLIB_RATTLE_H
#define HNSWLIB_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Verified scalar squared L2 distance (Regime B exact binary32 model of L2Sqr).
 *
 * Preconditions:
 *   - a_ptr != NULL (when a_len > 0), b_ptr != NULL (when b_len > 0)
 *   - n <= 65536
 *   - n <= a_len && n <= b_len
 */
float hnswlib_rattle_l2sqr_base(
    const float *a_ptr, size_t a_len,
    const float *b_ptr, size_t b_len,
    size_t n);

/*
 * Verified 4-way unrolled AVX2+FMA (f32x8) squared L2 distance
 * (Regime C: exact rational equivalence over Q + Near/Estimate forward bound).
 *
 * Preconditions:
 *   - a_ptr != NULL (when a_len > 0), b_ptr != NULL (when b_len > 0)
 *   - n <= 65536
 *   - n <= a_len && n <= b_len
 */
float hnswlib_rattle_l2sqr_opt(
    const float *a_ptr, size_t a_len,
    const float *b_ptr, size_t b_len,
    size_t n);

#ifdef __cplusplus
}
#endif

#endif /* HNSWLIB_RATTLE_H */
