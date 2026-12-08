#include <stdint.h>
#include "../src/minuscule.h"

#ifndef ATTENTION_H
#define ATTENTION_H

typedef struct {
    Matrix query;
    Matrix key;
    Matrix value;
    uint32_t head_dimensions;
} AttentionHead;

// Multihead self attention
typedef struct {
    AttentionHead* heads;
    uint32_t n_heads;

    Matrix cached_input;
} Attention;

static inline Attention attention_new(uint32_t embedding_dimensions /*how many values in each embedding*/, uint32_t n_heads) {
    assert(n_heads > 0);
    assert(embedding_dimensions % n_heads == 0);
    
    const uint32_t head_dimensions = embedding_dimensions / n_heads;

    Attention attention;
    attention.n_heads = n_heads;
    attention.heads = malloc(n_heads * sizeof(AttentionHead));

    for (uint32_t i = 0; i < n_heads; ++i) {
        attention.heads[i] = (AttentionHead){
            .query = mat_new(embedding_dimensions, head_dimensions),
            .key   = mat_new(embedding_dimensions, head_dimensions),
            .value = mat_new(embedding_dimensions, head_dimensions),
            .head_dimensions = head_dimensions,
        };

        mat_random(&attention.heads[i].query, -1, 1);
        mat_random(&attention.heads[i].key,   -1, 1);
        mat_random(&attention.heads[i].value, -1, 1);
    }

    return attention;
}

static inline float _dot(const float* a, const float* b, uint32_t n) {
    assert(a);
    assert(b);
    float dot = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
        dot += a[i] * b[i];
    return dot;
}

static inline void _vec_add(const float* a, float* b, uint32_t n) {
    assert(a);
    assert(b);
    for (uint32_t i = 0; i < n; ++i)
        b[i] += a[i];
}

static inline void _softmax(float* values, uint32_t n, float temperatur) {
    if (n == 0) return;
    
    float max = values[0];
    float sum = 0.0f;

    for (uint32_t i = 1; i < n; ++i)
        if (max < values[i])
            max = values[i];

    for (uint32_t i = 0; i < n; ++i)
        values[i] = expf((values[i] - max) / temperatur);

    for (uint32_t i = 0; i < n; ++i)
        sum += values[i];

    for (uint32_t i = 0; i < n; ++i)
        values[i] = values[i] / sum;
}

static inline void _attention_head_forward(AttentionHead* head, Matrix* inout) {
    const uint32_t n = inout->cols;

    Matrix* queries = calloc(n, sizeof(Matrix));
    Matrix* keys    = calloc(n, sizeof(Matrix));
    Matrix* values  = calloc(n, sizeof(Matrix));
    Matrix temp_mat = {0};

    for (uint32_t i = 0; i < n; ++i) {
        Matrix slice = mat_get_column_slice(inout, i);
        mat_mul_into(&head->query, &slice, &queries[i], false, false, true);
        mat_mul_into(&head->key,   &slice, &keys   [i], false, false, true);
        mat_mul_into(&head->value, &slice, &values [i], false, false, true);
    }

    float dot_products[n][n];

    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t i = 0; i < n; ++i) {
            if (i > j) dot_products[i][j] = -__FLT_MAX__;
            else       dot_products[i][j] = _dot(queries[i].values, keys[j].values, mat_elements(&queries[i]));
        }
    }

    for (uint32_t i = 0; i < n; ++i) {
        _softmax(dot_products[i], n, sqrtf((float)head->head_dimensions));
    }

    for (uint32_t i = 0; i < n; ++i) {
        // Output for token i
    
        for (uint32_t j = 0; j <= i; ++j) {
            // Add values[j] * attention_weights[i][j]
        }
    }
}

static inline void attention_forward(Attention* attention, const Matrix* input, Matrix* output, bool train) {
    assert(attention);
    assert(input);
    assert(output);

    if (train) mat_copy_into(input, &attention->cached_input);

    mat_copy_into(input, output);

    for (uint32_t i = 0; i < attention->n_heads; ++i)
        _attention_head_forward(&attention->heads[i], output);
}

#endif