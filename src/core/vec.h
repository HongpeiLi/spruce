/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Growable arrays of int32_t and double. */

#ifndef PF_VEC_H
#define PF_VEC_H

#include "status.h"
#include <stdint.h>
#include <stdlib.h>

typedef struct
{
    int32_t *data;
    int64_t count, capacity;
} PfIntVec;

typedef struct
{
    double *data;
    int64_t count, capacity;
} PfDblVec;

static inline PfStatus pf_grow(void **data, int64_t *capacity, int64_t needed,
                               size_t size)
{
    if (needed <= *capacity) return PF_OK;
    int64_t next = *capacity > 0 ? *capacity : 16;
    while (next < needed) next *= 2;
    void *grown = realloc(*data, (size_t) next * size);
    if (!grown) return PF_NO_MEMORY;
    *data = grown;
    *capacity = next;
    return PF_OK;
}

static inline PfStatus pf_int_reserve(PfIntVec *v, int64_t count)
{
    return pf_grow((void **) &v->data, &v->capacity, count, sizeof(int32_t));
}

static inline PfStatus pf_dbl_reserve(PfDblVec *v, int64_t count)
{
    return pf_grow((void **) &v->data, &v->capacity, count, sizeof(double));
}

static inline PfStatus pf_int_push(PfIntVec *v, int32_t value)
{
    if (pf_int_reserve(v, v->count + 1) != PF_OK) return PF_NO_MEMORY;
    v->data[v->count++] = value;
    return PF_OK;
}

static inline PfStatus pf_dbl_push(PfDblVec *v, double value)
{
    if (pf_dbl_reserve(v, v->count + 1) != PF_OK) return PF_NO_MEMORY;
    v->data[v->count++] = value;
    return PF_OK;
}

static inline void pf_int_free(PfIntVec *v)
{
    free(v->data);
    v->data = NULL;
    v->count = v->capacity = 0;
}

static inline void pf_dbl_free(PfDblVec *v)
{
    free(v->data);
    v->data = NULL;
    v->count = v->capacity = 0;
}

#endif
