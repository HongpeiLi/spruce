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
    FACE_HEADER /* the columns follow, or (base, base_coord) and the index map */
};

#define FACE_SLOT_BITS 31

static int64_t pack(bool affine, int32_t cone, int32_t slot)
{
    return ((int64_t) affine << (2 * FACE_SLOT_BITS)) |
           ((int64_t) cone << FACE_SLOT_BITS) | slot;
}

void sp_faces_direct_of(const SpruceProblem *problem, int32_t *direct_of)
{
    for (int32_t k = 0, kept = 0; k < problem->n_cones; ++k)
        if (!sp_cone_orthant(problem->cones[k].type, problem->cones[k].dim))
            direct_of[kept++] = k;
}

SpStatus sp_face_map_create(SpFaceMap *map, const SpModel *model,
                            const int32_t *direct_of, const SpCones *cones)
{
    memset(map, 0, sizeof(*map));
    map->cones = cones->count;
    map->cols = model->n;
    map->affine = malloc((size_t) (map->cones + 1) * sizeof(bool));
    map->col_cone = malloc((size_t) (2 * map->cols + 1) * sizeof(int32_t));
    if (!map->affine || !map->col_cone)
    {
        sp_face_map_free(map);
        return SP_NO_MEMORY;
    }
    map->col_slot = map->col_cone + map->cols;
    for (int32_t k = 0; k < map->cones; ++k) map->affine[k] = cones->cone[k].affine;
    for (int32_t j = 0; j < map->cols; ++j) map->col_cone[j] = map->col_slot[j] = -1;
    for (int32_t k = 0; k < model->n_cones; ++k)
        for (int32_t s = 0; s < model->cones[k].dim; ++s)
        {
            map->col_cone[model->cones[k].index[s]] = direct_of[k];
            map->col_slot[model->cones[k].index[s]] = s;
        }
    return SP_OK;
}

void sp_face_map_free(SpFaceMap *map)
{
    free(map->affine);
    free(map->col_cone);
    memset(map, 0, sizeof(*map));
}

bool sp_record_is_face(const SpRecord *record)
{
    return record->kind == SP_REC_RESTRICT_CONE &&
           (sp_record_capabilities(record) & SP_CAN_FACE_DUAL);
}

bool sp_tape_has_face(const SpTape *tape)
{
    for (int64_t r = 0; r < tape->count; ++r)
    {
        if (tape->kind[r] != SP_REC_RESTRICT_CONE) continue;
        const SpRecord record = sp_tape_record(tape, r);
        if (sp_record_is_face(&record)) return true;
    }
    return false;
}

static SpStatus add_key(SpFaceBuilder *builder, bool affine, int32_t cone,
                        int32_t slot)
{
    if (sp_grow((void **) &builder->keys, &builder->capacity, builder->count + 1,
                sizeof(int64_t)) != SP_OK)
        return SP_NO_MEMORY;
    builder->keys[builder->count++] = pack(affine, cone, slot);
    return SP_OK;
}

/* The zero slots of an affine cone's face in its base: those of its marked entries,
 * for PSD every pair of indices of the map that holds a marked one. */
static SpStatus add_affine(SpFaceBuilder *builder, const SpRecord *record,
                           SpruceConeType type, int32_t entries)
{
    const int32_t base = record->idx[FACE_HEADER];
    const int32_t *map = record->idx + FACE_HEADER + 1;
    const double *mark = record->val + FACE_HEADER + 1;
    if (base < 0) return SP_INVALID;
    SpStatus status = SP_OK;
    for (int32_t e = 0; e < entries && status == SP_OK; ++e)
    {
        if (map[e] < 0) return SP_INVALID;
        if (type != SPRUCE_PSD)
        {
            if (mark[e] != 0.0) status = add_key(builder, true, base, map[e]);
            continue;
        }
        for (int32_t f = 0; f <= e && status == SP_OK; ++f)
            if (mark[e] != 0.0 || mark[f] != 0.0)
                status = add_key(builder, true, base,
                                 sp_geometry_psd_slot(map[e], map[f]));
    }
    return status;
}

/* Column x of a direct cone, zero on a face. */
static SpStatus add_column(SpFaceBuilder *builder, int32_t x, const SpFaceMap *map)
{
    const int32_t cone = map->col_cone[x], slot = map->col_slot[x];
    if (cone < 0 || slot < 0) return SP_INVALID;
    if (builder->zero) builder->zero[x] = 1;
    return add_key(builder, false, cone, slot);
}

SpStatus sp_faces_add(SpFaceBuilder *builder, const SpRecord *record,
                      const SpFaceMap *map)
{
    if (record->kind != SP_REC_RESTRICT_CONE || record->len < FACE_HEADER)
        return SP_INVALID;
    const int32_t k = record->idx[FACE_CONE], dim = record->idx[FACE_DIM];
    const int32_t order = record->idx[FACE_ORDER];
    if (k < 0 || k >= map->cones || dim < 0 || order < 0) return SP_INVALID;
    const SpruceConeType type = (SpruceConeType) record->idx[FACE_TYPE];
    if (map->affine[k])
    {
        const int32_t entries = type == SPRUCE_PSD ? order : dim;
        if (record->len < FACE_HEADER + 1 + entries) return SP_INVALID;
        return add_affine(builder, record, type, entries);
    }
    if (record->len < FACE_HEADER + dim) return SP_INVALID;
    for (int32_t s = 0; s < dim; ++s)
    {
        if (record->val[FACE_HEADER + s] == 0.0) continue; /* not zero on the face */
        const int32_t x = record->idx[FACE_HEADER + s];
        if (x < 0 || x >= map->cols) return SP_INVALID;
        const SpStatus status = add_column(builder, x, map);
        if (status != SP_OK) return status;
    }
    return SP_OK;
}

/* The columns that joined one that is zero on a face are zero with it. */
static SpStatus add_joined(SpFaceBuilder *builder, const SpRecord *fold,
                           const SpFaceMap *map)
{
    const int32_t *cols;
    int64_t at = 0;
    for (int32_t size; (size = sp_fold_class(fold, &at, &cols));)
        for (int32_t t = 1; builder->zero[cols[0]] && t < size; ++t)
        {
            const SpStatus status = add_column(builder, cols[t], map);
            if (status != SP_OK) return status;
        }
    return SP_OK;
}

static int compare_keys(const void *a, const void *b)
{
    const int64_t x = *(const int64_t *) a, y = *(const int64_t *) b;
    return (x > y) - (x < y);
}

SpStatus sp_faces_finish(SpFaceBuilder *builder, SpFaceList *list)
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
    list->faces = malloc((size_t) (faces > 0 ? faces : 1) * sizeof(SpruceFace));
    list->slots = malloc((size_t) (distinct > 0 ? distinct : 1) * sizeof(int32_t));
    if (!list->faces || !list->slots)
    {
        sp_faces_free(list);
        sp_faces_builder_free(builder);
        return SP_NO_MEMORY;
    }
    const int64_t mask = ((int64_t) 1 << FACE_SLOT_BITS) - 1;
    for (int64_t t = 0; t < distinct; ++t)
    {
        const int64_t group = keys[t] >> FACE_SLOT_BITS;
        if (t == 0 || group != keys[t - 1] >> FACE_SLOT_BITS)
        {
            SpruceFace *face = &list->faces[list->count++];
            face->affine = (int32_t) (group >> FACE_SLOT_BITS);
            face->cone = (int32_t) (group & mask);
            face->n_zero = 0;
            face->zero = list->slots + t;
        }
        list->slots[t] = (int32_t) (keys[t] & mask);
        ++list->faces[list->count - 1].n_zero;
    }
    sp_faces_builder_free(builder);
    return SP_OK;
}

/* From the last record to the first, so that a fold finds the faces found after
 * it. */
SpStatus sp_faces_collect(const SpTape *tape, const SpFaceMap *map, SpFaceList *list)
{
    SpFaceBuilder builder = {0};
    for (int64_t r = 0; r < tape->count && !builder.zero; ++r)
        if (tape->kind[r] == SP_REC_FOLD &&
            !(builder.zero = calloc((size_t) map->cols + 1, 1)))
        {
            memset(list, 0, sizeof(*list));
            return SP_NO_MEMORY;
        }
    for (int64_t r = tape->count - 1; r >= 0; --r)
    {
        const SpRecord record = sp_tape_record(tape, r);
        SpStatus status = SP_OK;
        if (record.kind == SP_REC_FOLD)
            status = add_joined(&builder, &record, map);
        else if (sp_record_is_face(&record))
            status = sp_faces_add(&builder, &record, map);
        if (status != SP_OK)
        {
            sp_faces_builder_free(&builder);
            memset(list, 0, sizeof(*list));
            return status;
        }
    }
    return sp_faces_finish(&builder, list);
}

void sp_faces_builder_free(SpFaceBuilder *builder)
{
    free(builder->keys);
    free(builder->zero);
    memset(builder, 0, sizeof(*builder));
}

void sp_faces_free(SpFaceList *list)
{
    free(list->faces);
    free(list->slots);
    memset(list, 0, sizeof(*list));
}
