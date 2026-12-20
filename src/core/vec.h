/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Growable arrays of int32_t and double. */

#ifndef SP_VEC_H
#define SP_VEC_H

#include "status.h"
#include <stdint.h>
#include <stdlib.h>

typedef struct
{
    int32_t *data;
    int64_t count, capacity;
} SpIntVec;

typedef struct
{
    double *data;
    int64_t count, capacity;
} SpDblVec;

static inline SpStatus sp_grow(void **data, int64_t *capacity, int64_t needed,
                               size_t size)
{
    if (needed <= *capacity) return SP_OK;
    int64_t next = *capacity > 0 ? *capacity : 16;
    while (next < needed) next *= 2;
    void *grown = realloc(*data, (size_t) next * size);
    if (!grown) return SP_NO_MEMORY;
    *data = grown;
    *capacity = next;
    return SP_OK;
}

static inline SpStatus sp_int_reserve(SpIntVec *v, int64_t count)
{
    return sp_grow((void **) &v->data, &v->capacity, count, sizeof(int32_t));
}

static inline SpStatus sp_dbl_reserve(SpDblVec *v, int64_t count)
{
    return sp_grow((void **) &v->data, &v->capacity, count, sizeof(double));
}

static inline SpStatus sp_int_push(SpIntVec *v, int32_t value)
{
    if (sp_int_reserve(v, v->count + 1) != SP_OK) return SP_NO_MEMORY;
    v->data[v->count++] = value;
    return SP_OK;
}

static inline SpStatus sp_dbl_push(SpDblVec *v, double value)
{
    if (sp_dbl_reserve(v, v->count + 1) != SP_OK) return SP_NO_MEMORY;
    v->data[v->count++] = value;
    return SP_OK;
}

static inline void sp_int_free(SpIntVec *v)
{
    free(v->data);
    v->data = NULL;
    v->count = v->capacity = 0;
}

static inline void sp_dbl_free(SpDblVec *v)
{
    free(v->data);
    v->data = NULL;
    v->count = v->capacity = 0;
}

#endif
