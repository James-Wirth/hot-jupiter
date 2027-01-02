#ifndef HJ_ENGINE_RNG_H
#define HJ_ENGINE_RNG_H

#include <math.h>
#include <stdint.h>

#define HJ_TWO_PI (2.0 * M_PI)

/* Per-system SplitMix64 PRNG. */
static inline uint64_t hj_splitmix64_next(uint64_t* state) {
    uint64_t s = *state + UINT64_C(0x9E3779B97F4A7C15);
    *state = s;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static inline double hj_rand_u01(uint64_t* state) {
    uint64_t r = hj_splitmix64_next(state);
    return ((double)(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline void hj_rand_normal_pair(uint64_t* state, double* out0, double* out1) {
    double u1 = hj_rand_u01(state);
    double u2 = hj_rand_u01(state);
    double r = sqrt(-2.0 * log(u1));
    double th = HJ_TWO_PI * u2;
    *out0 = r * cos(th);
    *out1 = r * sin(th);
}

#endif /* HJ_ENGINE_RNG_H */
