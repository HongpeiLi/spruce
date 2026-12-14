/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The proper faces on the tape, as the presolver lists them (design §10): per cone
 * of the input problem, the slots that are zero on the face its cone was reduced to.
 *
 * A face is read from the record restrict_cone writes, through the part every form
 * shares (restrict_cone.c): the cone before the change, (k, alpha) (form, 0) (type,
 * affine) (order, 0) (dim, 0), then, for a direct cone, its dim columns in slot
 * order, each (column, mark); for an affine one (base, base_coord) and its index
 * map, each entry (entry, mark): a slot of its base, or a PSD index of it standing
 * for its row and column. Mark 1 puts the coordinate, or the index's row and column,
 * in Z, zero on the face. The forms write what else they need after it. Which
 * records are proper faces their capabilities say (PF_CAN_FACE_DUAL,
 * pf_record_capabilities). A column names its input cone and slot whatever
 * restrictions and splits came before, since a column of a direct cone belongs to
 * one input cone at one slot; an affine cone names its input cone itself, its base.
 */

#ifndef PF_RECOVER_FACES_H
#define PF_RECOVER_FACES_H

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
} PfFaceMap;

/* The input direct cone of each direct cone of the model, whose copy drops the
 * orthants and keeps the others in order (design §5): `direct_of` has room for the
 * input's direct cones. */
void pf_faces_direct_of(const PreFOSProblem *problem, int32_t *direct_of);

/* The map of a workspace built on `model` (its cone table, which keeps the cones
 * that went, and the model's cones), `direct_of` as pf_faces_direct_of gives it. */
PfStatus pf_face_map_create(PfFaceMap *map, const PfModel *model,
                            const int32_t *direct_of, const PfCones *cones);

void pf_face_map_free(PfFaceMap *map);

/* The faces, in the public form: one per input cone, its zero slots increasing,
 * ordered by direct cones, then affine ones, each by index. */
typedef struct
{
    int32_t count;
    PreFOSFace *faces;
    int32_t *slots; /* the zero slots of every face, face after face */
} PfFaceList;

/* The zero coordinates of faces as they are read, before they are grouped: (affine,
 * cone, slot) packed into keys whose order is the list's. */
typedef struct
{
    int64_t *keys;
    int64_t count, capacity;
} PfFaceBuilder;

/* Whether a record is a proper face: restrict_cone with PF_CAN_FACE_DUAL. */
bool pf_record_is_face(const PfRecord *record);

/* Adds the zero coordinates of a record of restrict_cone, whatever its
 * capabilities. Returns PF_INVALID for a record of another kind or a coordinate the
 * map does not place. */
PfStatus pf_faces_add(PfFaceBuilder *builder, const PfRecord *record,
                      const PfFaceMap *map);

/* Groups what was added into the list, and empties the builder. */
PfStatus pf_faces_finish(PfFaceBuilder *builder, PfFaceList *list);

/* The proper faces on the tape (pf_record_is_face). */
PfStatus pf_faces_collect(const PfTape *tape, const PfFaceMap *map,
                          PfFaceList *list);

/* Whether the tape holds a proper face: the list is then worth a map. */
bool pf_tape_has_face(const PfTape *tape);

void pf_faces_builder_free(PfFaceBuilder *builder);
void pf_faces_free(PfFaceList *list);

#endif
