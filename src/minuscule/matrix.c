#include "matrix.h"

struct Matrix {
    uint64_t rows;
    uint64_t cols;
    float data[];
};

Matrix mat_new(uint64_t rows, uint64_t cols) {
    assert(rows > 0);
    assert(cols > 0);
    
    Matrix m = calloc(1, sizeof(struct Matrix) + rows * cols * sizeof(float));
    if (!m) return NULL;

    m->rows = rows;
    m->cols = cols;

    return m;
}

void mat_free(Matrix* m) {
    if (!m || !*m) return;
    free(*m);
    *m = NULL;
}

void mat_zero(Matrix m) {
    assert(m);
    memset(m->data, 0x00, m->rows * m->cols * sizeof(float));
}

uint64_t mat_rows(const_Matrix m) {
    assert(m);
    return m->rows;
}

uint64_t mat_cols(const_Matrix m) {
    assert(m);
    return m->cols;
}

uint64_t mat_elem_count(const_Matrix m) {
    assert(m);
    return m->rows * m->cols;
}

Matrix mat_copy(const_Matrix m) {
    assert(m);
    Matrix result = mat_new(m->rows, m->cols);
    mat_copy_into(m, &result);
    return result;
}

void mat_copy_into(const_Matrix a, Matrix* b) {
    assert(a);
    assert(b && *b);

    mat_reshape(b, a->rows, a->cols);

    const uint64_t n = mat_elem_count(a);

    for (uint64_t i = 0; i < n; ++i)
        (*b)->data[i] = a->data[i];
}

void mat_move_into(Matrix* a, Matrix* b) {
    mat_free(b);
    *b = *a;
    *a = NULL;
}

static inline uint64_t mat_index(uint64_t row, uint64_t col, uint64_t rows, uint64_t cols) {
    (void)cols;
    return row + col * rows;
}

float mat_at_const(const_Matrix m, uint64_t row, uint64_t col) {
    assert(m);
    assert(row < m->rows);
    assert(col < m->cols);
    return m->data[mat_index(row, col, m->rows, m->cols)];
}

float* mat_at(Matrix m, uint64_t row, uint64_t col) {
    assert(m);
    assert(row < m->rows);
    assert(col < m->cols);
    return &m->data[mat_index(row, col, m->rows, m->cols)];
}

float mat_linear_at_const(const_Matrix m, uint64_t index) {
    assert(m);
    assert(index < m->rows * m->cols);
    return m->data[index];
}

float* mat_linear_at(Matrix m, uint64_t index) {
    assert(m);
    assert(index < m->rows * m->cols);
    return &m->data[index];
}

void mat_reshape(Matrix* m, uint64_t rows, uint64_t cols) {
    assert(m);
    assert(*m);
    if ((*m)->rows != rows || (*m)->cols != cols) {
        mat_free(m);
        (*m) = mat_new(rows, cols);
    } else {
        mat_zero(*m);
    }
}

bool mat_same_shape(const_Matrix a, const_Matrix b) {
    assert(a);
    assert(b);
    return a->rows == b->rows && a->cols == b->cols;
}

void mat_add(Matrix a, const_Matrix b) {
    assert(a);
    assert(b);
    assert(mat_same_shape(a, b));

    const uint64_t n = mat_elem_count(a);
    
    for (uint64_t i = 0; i < n; ++i)
        a->data[i] += b->data[i];
}

void mat_sub(Matrix a, const_Matrix b) {
    assert(a);
    assert(b);
    assert(mat_same_shape(a, b));

    const uint64_t n = mat_elem_count(a);
    
    for (uint64_t i = 0; i < n; ++i)
        a->data[i] -= b->data[i];
}

void mat_mulf(Matrix m, float f) {
    assert(m);

    const uint64_t n = mat_elem_count(m);

    for (uint64_t i = 0; i < n; ++i)
        m->data[i] *= f;
}

void mat_divf(Matrix m, float f) {
    assert(m);

    const uint64_t n = mat_elem_count(m);

    for (uint64_t i = 0; i < n; ++i)
        m->data[i] /= f;
}

static inline void mat_mul_into_nn(const_Matrix a, const_Matrix b, Matrix out, uint64_t m, uint64_t n, uint64_t p) {
    for (uint64_t k = 0; k < p; ++k)
        for (uint64_t j = 0; j < n; ++j)
            for (uint64_t i = 0; i < m; ++i)
                *mat_at(out, i, k) +=
                    mat_at_const(a, i, j) *
                    mat_at_const(b, j, k);
}

static inline void mat_mul_into_nt(const_Matrix a, const_Matrix b, Matrix out, uint64_t m, uint64_t n, uint64_t p) {
    for (uint64_t k = 0; k < p; ++k)
        for (uint64_t j = 0; j < n; ++j)
            for (uint64_t i = 0; i < m; ++i)
                *mat_at(out, i, k) +=
                    mat_at_const(a, i, j) *
                    mat_at_const(b, k, j);
}

static inline void mat_mul_into_tn(const_Matrix a, const_Matrix b, Matrix out, uint64_t m, uint64_t n, uint64_t p) {
    for (uint64_t k = 0; k < p; ++k)
        for (uint64_t i = 0; i < m; ++i)
            for (uint64_t j = 0; j < n; ++j)
                *mat_at(out, i, k) +=
                    mat_at_const(a, j, i) *
                    mat_at_const(b, j, k);
}

static inline void mat_mul_into_tt(const_Matrix a, const_Matrix b, Matrix out, uint64_t m, uint64_t n, uint64_t p) {
    for (uint64_t k = 0; k < p; ++k)
        for (uint64_t i = 0; i < m; ++i)
            for (uint64_t j = 0; j < n; ++j)
                *mat_at(out, i, k) +=
                    mat_at_const(a, j, i) *
                    mat_at_const(b, k, j);
}

void mat_mul_into(const_Matrix a, const_Matrix b, Matrix* out, bool transpose_a, bool transpose_b, bool zero_out) {
    assert(a);
    assert(b);
    assert(out);

    const uint64_t a_rows = (transpose_a ? a->cols : a->rows);
    const uint64_t a_cols = (transpose_a ? a->rows : a->cols);
    const uint64_t b_rows = (transpose_b ? b->cols : b->rows);
    const uint64_t b_cols = (transpose_b ? b->rows : b->cols);

    assert(a_cols == b_rows);

    const uint64_t m = a_rows;
    const uint64_t n = a_cols;
    const uint64_t p = b_cols;

    mat_reshape(out, a_rows, b_cols);
    if (zero_out) mat_zero(*out);

    const uint8_t flag = (uint8_t)(transpose_a << 1) | (uint8_t)(transpose_b << 0);

    switch (flag) {
        case (false << 1) | (false << 0): {mat_mul_into_nn(a, b, *out, m, n, p); break;}
        case (true  << 1) | (false << 0): {mat_mul_into_tn(a, b, *out, m, n, p); break;}
        case (false << 1) | (true  << 0): {mat_mul_into_nt(a, b, *out, m, n, p); break;}
        case (true  << 1) | (true  << 0): {mat_mul_into_tt(a, b, *out, m, n, p); break;}
        default: __builtin_unreachable();
    }
}

void mat_for_each(Matrix m, for_each_func_t for_each_func, void* user_data) {
    assert(m);
    assert(for_each_func);

    const uint64_t cols = m->cols;
    const uint64_t rows = m->rows;

    float* ptr = m->data;

    for (uint64_t j = 0; j < cols; ++j) {
        for (uint64_t i = 0; i < rows; ++i) {
            *ptr = for_each_func(*ptr, i, j, user_data);
            ptr += 1;
        }
    }
}