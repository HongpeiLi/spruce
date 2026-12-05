/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/matrix.h"
#include "test.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 3 x 4, rows given unsorted and with an explicit zero:
 *   [ 1 0 2 0 ]
 *   [ 0 0 0 0 ]
 *   [ 0 3 0 4 ] */
static PfStatus small(PfMatrix *A)
{
    const int64_t start[] = {0, 3, 3, 5};
    const int32_t col[] = {2, 0, 1, 3, 1};
    const double val[] = {2.0, 1.0, 0.0, 4.0, 3.0};
    return pf_matrix_from_csr(A, 3, 4, start, col, val);
}

static int construction(void)
{
    PfMatrix A;
    CHECK(small(&A) == PF_OK);
    CHECK(pf_matrix_check(&A) && A.nnz == 4);
    CHECK(pf_matrix_len(&A, 0) == 2 && pf_matrix_cols(&A, 0)[0] == 0);
    CHECK(pf_matrix_get(&A, 0, 2) == 2.0 && pf_matrix_get(&A, 1, 1) == 0.0);
    CHECK(pf_matrix_get(&A, 2, 1) == 3.0 && pf_matrix_find(&A, 2, 2) == -1);
    pf_matrix_destroy(&A);

    const int64_t start[] = {0, 2};
    const int32_t duplicate[] = {1, 1}, outside[] = {0, 7};
    const double val[] = {1.0, 2.0}, nan[] = {1.0, NAN};
    CHECK(pf_matrix_from_csr(&A, 1, 4, start, duplicate, val) == PF_INVALID);
    CHECK(pf_matrix_from_csr(&A, 1, 4, start, outside, val) == PF_INVALID);
    CHECK(pf_matrix_from_csr(&A, 1, 4, start, outside, nan) == PF_INVALID);
    /* A duplicate that only sorting brings together, and bad row starts. */
    const int64_t three[] = {0, 3}, decreasing[] = {0, 2, 1}, offset[] = {1, 2};
    const int32_t apart[] = {3, 1, 3};
    const double vals[] = {1.0, 2.0, 3.0};
    CHECK(pf_matrix_from_csr(&A, 1, 4, three, apart, vals) == PF_INVALID);
    CHECK(pf_matrix_from_csr(&A, 2, 4, decreasing, outside, val) == PF_INVALID);
    CHECK(pf_matrix_from_csr(&A, 1, 4, offset, outside, val) == PF_INVALID);
    return 0;
}

/* Whether a matrix and a CSR matrix hold the same rows. */
static bool same_rows(const PfMatrix *A, const PfCsr *csr)
{
    if (A->rows != csr->rows || A->cols != csr->cols || A->nnz != csr->nnz)
        return false;
    for (int32_t i = 0; i < A->rows; ++i)
    {
        const int64_t length = csr->row_start[i + 1] - csr->row_start[i];
        if (pf_matrix_len(A, i) != length) return false;
        const int64_t at = csr->row_start[i];
        for (int64_t k = 0; k < length; ++k)
            if (pf_matrix_cols(A, i)[k] != csr->col[at + k] ||
                pf_matrix_vals(A, i)[k] != csr->val[at + k])
                return false;
    }
    return true;
}

/* The CSR copy keeps sorted rows as they are, sorts the others (a long one through
 * the merge sort), drops zeros and rejects what pf_matrix_from_csr rejects. */
static int copies(void)
{
    enum
    {
        LONG = 40
    };
    int64_t start[] = {0, 3, 3, 5, 5 + LONG};
    int32_t col[5 + LONG] = {2, 0, 1, 1, 3};
    double val[5 + LONG] = {2.0, 1.0, 0.0, 3.0, 4.0};
    for (int k = 0; k < LONG; ++k)
    {
        col[5 + k] = LONG - 1 - k;
        val[5 + k] = (double) (k + 1);
    }
    PfMatrix A;
    PfCsr csr;
    CHECK(pf_matrix_from_csr(&A, 4, LONG, start, col, val) == PF_OK);
    CHECK(pf_csr_copy(&csr, 4, LONG, start, col, val) == PF_OK);
    CHECK(pf_matrix_check(&A) && same_rows(&A, &csr) && csr.nnz == 4 + LONG);
    CHECK(csr.row_start[1] == 2 && csr.col[0] == 0 && csr.col[1] == 2);
    CHECK(csr.col[2] == 1 && csr.val[2] == 3.0); /* sorted row: as it was */
    for (int k = 0; k < LONG; ++k)
        CHECK(csr.col[4 + k] == k && csr.val[4 + k] == (double) (LONG - k));
    pf_matrix_destroy(&A);
    pf_csr_destroy(&csr);
    col[5 + LONG / 2] = col[5];
    CHECK(pf_csr_copy(&csr, 4, LONG, start, col, val) == PF_INVALID);
    CHECK(pf_matrix_from_csr(&A, 4, LONG, start, col, val) == PF_INVALID);
    col[5 + LONG / 2] = LONG;
    CHECK(pf_csr_copy(&csr, 4, LONG, start, col, val) == PF_INVALID);
    CHECK(csr.row_start == NULL && csr.nnz == 0);
    return 0;
}

static int transpose(void)
{
    PfMatrix A, T;
    CHECK(small(&A) == PF_OK && pf_matrix_transpose(&A, &T) == PF_OK);
    CHECK(pf_matrix_check(&T) && T.rows == 4 && T.cols == 3 && T.nnz == 4);
    for (int32_t i = 0; i < A.rows; ++i)
        for (int32_t j = 0; j < A.cols; ++j)
            CHECK(pf_matrix_get(&A, i, j) == pf_matrix_get(&T, j, i));
    pf_matrix_destroy(&A);
    pf_matrix_destroy(&T);
    return 0;
}

static int editing(void)
{
    PfMatrix A;
    CHECK(small(&A) == PF_OK);
    CHECK(pf_matrix_set(&A, 1, 3, 5.0) == PF_OK && pf_matrix_get(&A, 1, 3) == 5.0);
    CHECK(pf_matrix_set(&A, 0, 1, -1.0) == PF_OK); /* insert in the middle */
    CHECK(pf_matrix_cols(&A, 0)[1] == 1 && pf_matrix_vals(&A, 0)[1] == -1.0);
    CHECK(pf_matrix_set(&A, 0, 1, 7.0) == PF_OK && A.nnz == 6); /* update */
    CHECK(pf_matrix_set(&A, 0, 0, 0.0) == PF_INVALID);
    CHECK(pf_matrix_remove(&A, 0, 0) && !pf_matrix_remove(&A, 0, 0) && A.nnz == 5);
    const int32_t cols[] = {0, 1, 2, 3};
    const double vals[] = {1.0, 2.0, 3.0, 4.0};
    CHECK(pf_matrix_replace_row(&A, 2, 4, cols, vals) == PF_OK && A.nnz == 7);
    pf_matrix_clear_row(&A, 1);
    CHECK(A.nnz == 6 && pf_matrix_len(&A, 1) == 0);
    int32_t first = -1;
    CHECK(pf_matrix_add_rows(&A, 2, &first) == PF_OK && first == 3 && A.rows == 5);
    CHECK(pf_matrix_set(&A, 4, 2, 9.0) == PF_OK && pf_matrix_get(&A, 4, 2) == 9.0);
    CHECK(pf_matrix_check(&A));
    pf_matrix_destroy(&A);
    return 0;
}

static int output(void)
{
    PfMatrix A;
    PfCsr csr;
    CHECK(small(&A) == PF_OK);
    /* Drop row 1 and column 2; keep the order of the rest. */
    const int32_t row_of[] = {0, 2}, col_map[] = {0, 1, -1, 2};
    CHECK(pf_matrix_to_csr(&A, row_of, 2, col_map, 3, &csr) == PF_OK);
    CHECK(csr.nnz == 3 && csr.row_start[1] == 1 && csr.row_start[2] == 3);
    CHECK(csr.col[0] == 0 && csr.val[0] == 1.0);
    CHECK(csr.col[1] == 1 && csr.val[1] == 3.0 && csr.col[2] == 2 &&
          csr.val[2] == 4.0);
    pf_csr_destroy(&csr);
    /* Every row, every column: the matrix as it is. */
    const int32_t rows[] = {0, 1, 2}, cols[] = {0, 1, 2, 3};
    CHECK(pf_matrix_to_csr(&A, rows, 3, cols, 4, &csr) == PF_OK);
    CHECK(same_rows(&A, &csr) && csr.row_start[0] == 0);
    pf_csr_destroy(&csr);
    pf_matrix_destroy(&A);
    return 0;
}

/* Random edits against a dense copy, through many moves and repacks. */
static int random_edits(void)
{
    enum
    {
        ROWS = 40,
        COLS = 30,
        STEPS = 20000
    };
    static double dense[ROWS][COLS];
    memset(dense, 0, sizeof(dense));
    const int64_t start[ROWS + 1] = {0};
    PfMatrix A;
    CHECK(pf_matrix_from_csr(&A, ROWS, COLS, start, NULL, NULL) == PF_OK);
    srand(12345);
    for (int step = 0; step < STEPS; ++step)
    {
        const int32_t i = rand() % ROWS, j = rand() % COLS, action = rand() % 10;
        if (action < 6)
        {
            const double v = (double) (rand() % 19 - 9);
            if (v != 0.0)
            {
                CHECK(pf_matrix_set(&A, i, j, v) == PF_OK);
                dense[i][j] = v;
            }
        }
        else if (action < 9)
        {
            CHECK(pf_matrix_remove(&A, i, j) == (dense[i][j] != 0.0));
            dense[i][j] = 0.0;
        }
        else
        {
            /* Replace the row by every column, which forces moves. */
            int32_t cols[COLS];
            double vals[COLS];
            for (int32_t k = 0; k < COLS; ++k)
            {
                cols[k] = k;
                vals[k] = dense[i][k] = (double) (k + 1);
            }
            CHECK(pf_matrix_replace_row(&A, i, COLS, cols, vals) == PF_OK);
        }
        if (step % 997 == 0) CHECK(pf_matrix_check(&A));
    }
    CHECK(pf_matrix_check(&A));
    int64_t nnz = 0;
    for (int32_t i = 0; i < ROWS; ++i)
        for (int32_t j = 0; j < COLS; ++j)
        {
            CHECK(pf_matrix_get(&A, i, j) == dense[i][j]);
            nnz += dense[i][j] != 0.0;
        }
    CHECK(nnz == A.nnz);
    pf_matrix_destroy(&A);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(construction, failures);
    RUN(copies, failures);
    RUN(transpose, failures);
    RUN(editing, failures);
    RUN(output, failures);
    RUN(random_edits, failures);
    return failures != 0;
}
