#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>

#ifndef SIMD_H
#define SIMD_H

typedef float f32x8 __attribute__((vector_size(32))); // 256 bits / 32 bytes

static inline void vec_add(const float* a, const float* b, float* out, uint32_t count) {
    uint32_t i = 0;

    f32x8 lhs, rhs, res;
    
    for (; i + 8 <= count; i += 8) {
        memcpy(&lhs, &a[i], sizeof(f32x8));
        memcpy(&rhs, &b[i], sizeof(f32x8));
        res = lhs + rhs;
        memcpy(&out[i], &res, sizeof(f32x8));
    }

    for (; i < count; ++i)
        out[i] = a[i] + b[i];
}

static inline void vec_dot(const float* a, const float* b, float* out, uint32_t count, bool accumulate) {
    uint32_t i = 0;

    f32x8 lhs, rhs, res = {0};

    float sum = (accumulate ? *out : 0);

    for (; i + 8 <= count; i += 8) {
        memcpy(&lhs, &a[i], sizeof(f32x8));
        memcpy(&rhs, &b[i], sizeof(f32x8));
        res += lhs * rhs;
    }

    for (uint32_t k = 0; k < 8; ++k)
        sum += res[k];

    for (; i < count; ++i)
        sum += a[i] * b[i];

    *out = sum;
}

static inline float* mat_at_row_major(float* values, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols) {
    if (row >= rows) return NULL;
    if (col >= cols) return NULL;
    return &values[col + row * cols];
}

static inline float mat_at_const_row_major(const float* values, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols) {
    assert(row < rows);
    assert(col < cols);
    return values[col + row * cols];
}

// A:    m * n
// B:    n * p
// Out:  m * p
// 
// Layout: Row-major
// [0, 1, 2]
// [3, 4, 5]
// [6, 7, 8]
// 
static inline void f32x8_mat_mul(const float* a, const float* b, float* out, uint32_t m, uint32_t n, uint32_t p) {
    if (!a || !b || !out) return;

    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t k = 0; k < p; ++k) {
            for (uint32_t j = 0; j < n; ++j) {
                *mat_at_row_major(out, i, k, m, p) +=
                    mat_at_const_row_major(a, i, j, m, n) *
                    mat_at_const_row_major(b, j, k, n, p);
            }
        }
    }
}

#endif