/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "faces.h"

#include "core/vec.h"

#include <stdlib.h>
#include <string.h>

/* The part of a record of restrict_cone that every form shares (faces.h). */
enum
{
    FACE_CONE = 0, /* (k, alpha) */
    FACE_FORM,
    FACE_TYPE,
    FACE_ORDER,
    FACE_DIM,
    FACE_HEADER /* the coordinates follow, (coordinate, mark) each */
};

#define FACE_SLOT_BITS 31

static int64_t pack(bool affine, int32_t cone, int32_t slot)
{
    return ((int64_t) affine << (2 * FACE_SLOT_BITS)) |
           ((int64_t) cone << FACE_SLOT_BITS) | slot;
}

void pf_faces_direct_of(const PreFOSProblem *problem, int32_t *direct_of)
{
    for (int32_t k = 0, kept = 0; k < problem->n_cones; ++k)
        if (!pf_cone_orthant(problem->cones[k].type, problem->cones[k].dim))
            direct_of[kept++] = k;
}

PfStatus pf_face_map_create(PfFaceMap *map, const PfModel *model,
                            const int32_t *direct_of, const PfCones *cones)
{
    memset(map, 0, sizeof(*map));
    map->cones = cones->count;
    map->cols = model->n;
    map->rows = model->G.rows;
    map->affine = malloc((size_t) (map->cones + 1) * sizeof(bool));
    map->col_cone = malloc((size_t) (2 * map->cols + 1) * sizeof(int32_t));
    map->row_cone = malloc((size_t) (2 * map->rows + 1) * sizeof(int32_t));
    if (!map->affine || !map->col_cone || !map->row_cone)
    {
        pf_face_map_free(map);
        return PF_NO_MEMORY;
    }
    map->col_slot = map->col_cone + map->cols;
    map->row_slot = map->row_cone + map->rows;
    for (int32_t k = 0; k < map->cones; ++k) map->affine[k] = cones->cone[k].affine;
    for (int32_t j = 0; j < map->cols; ++j) map->col_cone[j] = map->col_slot[j] = -1;
    for (int32_t k = 0; k < model->n_cones; ++k)
        for (int32_t s = 0; s < model->cones[k].dim; ++s)
        {
            map->col_cone[model->cones[k].index[s]] = direct_of[k];
            map->col_slot[model->cones[k].index[s]] = s;
        }
    for (int32_t k = 0, r = 0; k < model->n_affine; ++k)
        for (int32_t s = 0; s < model->affine[k].dim; ++s, ++r)
        {
            map->row_cone[r] = k;
            map->row_slot[r] = s;
        }
    return PF_OK;
}

void pf_face_map_free(PfFaceMap *map)
{
    free(map->affine);
    free(map->col_cone);
    free(map->row_cone);
    memset(map, 0, sizeof(*map));
}

bool pf_record_is_face(const PfRecord *record)
{
    return record->kind == PF_REC_RESTRICT_CONE &&
           (pf_record_capabilities(record) & PF_CAN_FACE_DUAL);
}

bool pf_tape_has_face(const PfTape *tape)
{
    for (int64_t r = 0; r < tape->count; ++r)
    {
        if (tape->kind[r] != PF_REC_RESTRICT_CONE) continue;
        const PfRecord record = pf_tape_record(tape, r);
        if (pf_record_is_face(&record)) return true;
    }
    return false;
}

PfStatus pf_faces_add(PfFaceBuilder *builder, const PfRecord *record,
                      const PfFaceMap *map)
{
    if (record->kind != PF_REC_RESTRICT_CONE || record->len < FACE_HEADER)
        return PF_INVALID;
    const int32_t k = record->idx[FACE_CONE], dim = record->idx[FACE_DIM];
    if (k < 0 || k >= map->cones || dim < 0 || record->len < FACE_HEADER + dim)
        return PF_INVALID;
    const bool affine = map->affine[k];
    for (int32_t s = 0; s < dim; ++s)
    {
        if (record->val[FACE_HEADER + s] == 0.0) continue; /* not zero on the face */
        const int32_t x = record->idx[FACE_HEADER + s];
        const int32_t lines = affine ? map->rows : map->cols;
        if (x < 0 || x >= lines) return PF_INVALID;
        const int32_t cone = affine ? map->row_cone[x] : map->col_cone[x];
        const int32_t slot = affine ? map->row_slot[x] : map->col_slot[x];
        if (cone < 0 || slot < 0) return PF_INVALID;
        if (pf_grow((void **) &builder->keys, &builder->capacity, builder->count + 1,
                    sizeof(int64_t)) != PF_OK)
            return PF_NO_MEMORY;
        builder->keys[builder->count++] = pack(affine, cone, slot);
    }
    return PF_OK;
}

static int compare_keys(const void *a, const void *b)
{
    const int64_t x = *(const int64_t *) a, y = *(const int64_t *) b;
    return (x > y) - (x < y);
}

PfStatus pf_faces_finish(PfFaceBuilder *builder, PfFaceList *list)
{
    memset(list, 0, sizeof(*list));
    const int64_t n = builder->count;
    int64_t *keys = builder->keys;
    if (n > 0) qsort(keys, (size_t) n, sizeof(int64_t), compare_keys);
    int64_t distinct = 0;
    int32_t faces = 0;
    for (int64_t t = 0; t < n; ++t)
    {
        if (t > 0 && keys[t] == keys[t - 1]) continue;
        if (distinct == 0 ||
            keys[t] >> FACE_SLOT_BITS != keys[distinct - 1] >> FACE_SLOT_BITS)
            ++faces;
        keys[distinct++] = keys[t];
    }
    list->faces = malloc((size_t) (faces > 0 ? faces : 1) * sizeof(PreFOSFace));
    list->slots = malloc((size_t) (distinct > 0 ? distinct : 1) * sizeof(int32_t));
    if (!list->faces || !list->slots)
    {
        pf_faces_free(list);
        pf_faces_builder_free(builder);
        return PF_NO_MEMORY;
    }
    const int64_t mask = ((int64_t) 1 << FACE_SLOT_BITS) - 1;
    for (int64_t t = 0; t < distinct; ++t)
    {
        const int64_t group = keys[t] >> FACE_SLOT_BITS;
        if (t == 0 || group != keys[t - 1] >> FACE_SLOT_BITS)
        {
            PreFOSFace *face = &list->faces[list->count++];
            face->affine = (int32_t) (group >> FACE_SLOT_BITS);
            face->cone = (int32_t) (group & mask);
            face->n_zero = 0;
            face->zero = list->slots + t;
        }
        list->slots[t] = (int32_t) (keys[t] & mask);
        ++list->faces[list->count - 1].n_zero;
    }
    pf_faces_builder_free(builder);
    return PF_OK;
}

PfStatus pf_faces_collect(const PfTape *tape, const PfFaceMap *map, PfFaceList *list)
{
    PfFaceBuilder builder = {0};
    for (int64_t r = 0; r < tape->count; ++r)
    {
        if (tape->kind[r] != PF_REC_RESTRICT_CONE) continue;
        const PfRecord record = pf_tape_record(tape, r);
        if (!pf_record_is_face(&record)) continue;
        const PfStatus status = pf_faces_add(&builder, &record, map);
        if (status != PF_OK)
        {
            pf_faces_builder_free(&builder);
            memset(list, 0, sizeof(*list));
            return status;
        }
    }
    return pf_faces_finish(&builder, list);
}

void pf_faces_builder_free(PfFaceBuilder *builder)
{
    free(builder->keys);
    memset(builder, 0, sizeof(*builder));
}

void pf_faces_free(PfFaceList *list)
{
    free(list->faces);
    free(list->slots);
    memset(list, 0, sizeof(*list));
}
