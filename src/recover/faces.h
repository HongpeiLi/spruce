/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The proper faces on the tape, as the presolver lists them: per cone of the input
 * problem, the slots that are zero on the face its cone was reduced to.
 *
 * A face is read from the record restrict_cone writes, through the part every form
 * shares (restrict_cone.c): the cone before the change, (k, alpha) (form, 0) (type,
 * affine) (order, 0) (dim, 0), then, for a direct cone, its dim columns in slot
 * order, each (column, mark); for an affine one (base, base_coord) and its index
 * map, each entry (entry, mark): a slot of its base, or a PSD index of it standing
 * for its row and column. Mark 1 puts the coordinate, or the index's row and column,
 * in Z, zero on the face. The forms write what else they need after it. Which
 * records are proper faces their capabilities say (SP_CAN_FACE_DUAL,
 * sp_record_capabilities). A column names its input cone and slot whatever
 * restrictions and splits came before, since a column of a direct cone belongs to
 * one input cone at one slot; an affine cone names its input cone itself, its
 * base.
 *
 * A face of a cone for which others stood aside (fold) is a face of each: an average
 * of points of a cone lies on a face only when every one of them does. Its zero
 * columns therefore stand for those that joined them before. */

#ifndef SP_RECOVER_FACES_H
#define SP_RECOVER_FACES_H

#include "core/cones.h"
#include "primitives/primitives.h"

/* Where the workspace's columns come from: per cone of the workspace whether it is
 * affine; per column the input direct cone and slot it holds, -1 outside every
 * cone. */
typedef struct
{
    int32_t cones, cols;
    bool *affine;
    int32_t *col_cone, *col_slot;
} SpFaceMap;

/* The input direct cone of each direct cone of the model, whose copy drops the
 * orthants and keeps the others in order: `direct_of` has room for the input's
 * direct cones. */
void sp_faces_direct_of(const SpruceProblem *problem, int32_t *direct_of);

/* The map of a workspace built on `model` (its cone table, which keeps the cones
 * that went, and the model's cones), `direct_of` as sp_faces_direct_of gives it. */
SpStatus sp_face_map_create(SpFaceMap *map, const SpModel *model,
                            const int32_t *direct_of, const SpCones *cones);

void sp_face_map_free(SpFaceMap *map);

/* The faces, in the public form: one per input cone, its zero slots increasing,
 * ordered by direct cones, then affine ones, each by index. */
typedef struct
{
    int32_t count;
    SpruceFace *faces;
    int32_t *slots; /* the zero slots of every face, face after face */
} SpFaceList;

/* The zero coordinates of faces as they are read, before they are grouped: (affine,
 * cone, slot) packed into keys whose order is the list's. */
typedef struct
{
    int64_t *keys;
    int64_t count, capacity;
    uint8_t *zero; /* per column: added; NULL unless a fold asks */
} SpFaceBuilder;

/* Whether a record is a proper face: restrict_cone with SP_CAN_FACE_DUAL. */
bool sp_record_is_face(const SpRecord *record);

/* Adds the zero coordinates of a record of restrict_cone, whatever its
 * capabilities. Returns SP_INVALID for a record of another kind or a coordinate the
 * map does not place. */
SpStatus sp_faces_add(SpFaceBuilder *builder, const SpRecord *record,
                      const SpFaceMap *map);

/* Groups what was added into the list, and empties the builder. */
SpStatus sp_faces_finish(SpFaceBuilder *builder, SpFaceList *list);

/* The proper faces on the tape (sp_record_is_face). */
SpStatus sp_faces_collect(const SpTape *tape, const SpFaceMap *map,
                          SpFaceList *list);

/* Whether the tape holds a proper face: the list is then worth a map. */
bool sp_tape_has_face(const SpTape *tape);

void sp_faces_builder_free(SpFaceBuilder *builder);
void sp_faces_free(SpFaceList *list);

#endif
