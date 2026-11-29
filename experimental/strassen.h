#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>

#ifndef STRASSEN_H
#define STRASSEN_H

#define STRASSEN_CUTOFF 32

static inline uint32_t align_up_pow2(uint32_t x) {
    if (x <= 1) return 1;
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1;
}

static inline uint32_t mat_index(uint32_t row, uint32_t col, uint32_t rows, uint32_t cols) {
    return row + col * rows;
}

static inline float* mat_at(float* values, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols) {
    assert(row < rows);
    assert(col < cols);
    return &values[mat_index(row, col, rows, cols)];
}

static inline float mat_at_const_else_zero(const float* values, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols) {
    if (row >= rows || col >= cols) return 0.0f;
    return values[mat_index(row, col, rows, cols)];
}

static inline void mat_add(const float* a, const float* b, float* out, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        out[i] = a[i] + b[i];
}

static inline void mat_sub(const float* a, const float* b, float* out, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        out[i] = a[i] - b[i];
}

__attribute__((noinline)) static void naive_matmul(const float* a, const float* b, float* out, uint32_t m, uint32_t n, uint32_t p) {
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t k = 0; k < p; ++k) {
            float sum = 0.0f;
            
            for (uint32_t j = 0; j < n; ++j) {
                sum +=
                    mat_at_const_else_zero(a, i, j, m, n) *
                    mat_at_const_else_zero(b, j, k, n, p);
            }

            *mat_at(out, i, k, m, p) = sum;
        }
    }
}

// A:    m * n
// B:    n * p
// Out:  m * p
// 
// Layout: Column-major
// [0, 3, 6]
// [1, 4, 7]
// [2, 5, 8]
// 
// A = [a11, a12]
//     [a21, a22]
// 
static inline void strassen(const float* a, const float* b, float* out, uint32_t m, uint32_t n, uint32_t p) {
    if (m <= STRASSEN_CUTOFF || n <= STRASSEN_CUTOFF || p <= STRASSEN_CUTOFF) {
        naive_matmul(a, b, out, m, n, p);
        return;
    }

    uint32_t m_padded = align_up_pow2(m);
    uint32_t n_padded = align_up_pow2(n);
    uint32_t p_padded = align_up_pow2(p);
    
    uint32_t m_half = m_padded / 2;
    uint32_t n_half = n_padded / 2;
    uint32_t p_half = p_padded / 2;

    uint32_t a_count   = m_half * n_half;
    uint32_t b_count   = n_half * p_half;
    uint32_t out_count = m_half * p_half;

    float* a_buffer = malloc(a_count * sizeof(float) * 5);

    float* a11 = (a_buffer + a_count * 0);
    float* a12 = (a_buffer + a_count * 1);
    float* a21 = (a_buffer + a_count * 2);
    float* a22 = (a_buffer + a_count * 3);
    float* a_temp = a_buffer + (a_count * 4);

    for (uint32_t j = 0; j < n_half; ++j) {
        for (uint32_t i = 0; i < m_half; ++i) {
            *mat_at(a11, i, j, m_half, n_half) = mat_at_const_else_zero(a, i, j, m, n);
            *mat_at(a12, i, j, m_half, n_half) = mat_at_const_else_zero(a, i, j + n_half, m, n);
            *mat_at(a21, i, j, m_half, n_half) = mat_at_const_else_zero(a, i + m_half, j, m, n);
            *mat_at(a22, i, j, m_half, n_half) = mat_at_const_else_zero(a, i + m_half, j + n_half, m, n);
        }
    }

    float* b_buffer = malloc(b_count * sizeof(float) * 5);

    float* b11 = (b_buffer + (b_count * 0));
    float* b12 = (b_buffer + (b_count * 1));
    float* b21 = (b_buffer + (b_count * 2));
    float* b22 = (b_buffer + (b_count * 3));
    float* b_temp = b_buffer + (b_count * 4);

    for (uint32_t j = 0; j < p_half; ++j) {
        for (uint32_t i = 0; i < n_half; ++i) {
            *mat_at(b11, i, j, n_half, p_half) = mat_at_const_else_zero(b, i, j, n, p);
            *mat_at(b12, i, j, n_half, p_half) = mat_at_const_else_zero(b, i, j + p_half, n, p);
            *mat_at(b21, i, j, n_half, p_half) = mat_at_const_else_zero(b, i + n_half, j, n, p);
            *mat_at(b22, i, j, n_half, p_half) = mat_at_const_else_zero(b, i + n_half, j + p_half, n, p);
        }
    }

    float* m_buffer = malloc(out_count * sizeof(float) * (7 + 4));

    float* m1 = m_buffer + (out_count * 0);
    float* m2 = m_buffer + (out_count * 1);
    float* m3 = m_buffer + (out_count * 2);
    float* m4 = m_buffer + (out_count * 3);
    float* m5 = m_buffer + (out_count * 4);
    float* m6 = m_buffer + (out_count * 5);
    float* m7 = m_buffer + (out_count * 6);

    float* c11 = m_buffer + (out_count * 7);
    float* c12 = m_buffer + (out_count * 8);
    float* c21 = m_buffer + (out_count * 9);
    float* c22 = m_buffer + (out_count * 10);

    memset(a_temp, 0, out_count * sizeof(float));
    memset(b_temp, 0, out_count * sizeof(float));

    mat_add(a11, a22, a_temp, a_count);
    mat_add(b11, b22, b_temp, b_count);
    strassen(a_temp, b_temp, m1, m_half, n_half, p_half);

    mat_add(a21, a22, a_temp, a_count);
    strassen(a_temp, b11, m2, m_half, n_half, p_half);

    mat_sub(b12, b22, b_temp, b_count);
    strassen(a11, b_temp, m3, m_half, n_half, p_half);

    mat_sub(b21, b11, b_temp, b_count);
    strassen(a22, b_temp, m4, m_half, n_half, p_half);
    
    mat_add(a11, a12, a_temp, a_count);
    strassen(a_temp, b22, m5, m_half, n_half, p_half);
    
    mat_sub(a21, a11, a_temp, a_count);
    mat_add(b11, b12, b_temp, b_count);
    strassen(a_temp, b_temp, m6, m_half, n_half, p_half);
    
    mat_sub(a12, a22, a_temp, a_count);
    mat_add(b21, b22, b_temp, b_count);
    strassen(a_temp, b_temp, m7, m_half, n_half, p_half);

    mat_add(m1,  m4, c11, out_count);
    mat_sub(c11, m5, c11, out_count);
    mat_add(c11, m7, c11, out_count);
    
    mat_add(m3, m5, c12, out_count);

    mat_add(m2, m4, c21, out_count);
    
    mat_sub(m1,  m2, c22, out_count);
    mat_add(c22, m3, c22, out_count);
    mat_add(c22, m6, c22, out_count);

    free(a_buffer);
    free(b_buffer);

    memset(out, 0, m * p * sizeof(float));

    for (uint32_t j = 0; j < p; ++j) {
        for (uint32_t i = 0; i < m; ++i) {
            float value = 0.0f;
    
            if (i < m_half && j < p_half)
                value = *mat_at(c11, i, j, m_half, p_half);
            else if (i < m_half)
                value = *mat_at(c12, i, j - p_half, m_half, p_half);
            else if (j < p_half)
                value = *mat_at(c21, i - m_half, j, m_half, p_half);
            else
                value = *mat_at(c22, i - m_half, j - p_half, m_half, p_half);
    
            *mat_at(out, i, j, m, p) = value;
        }
    }

    free(m_buffer);
}

#endif // STRASSEN_H