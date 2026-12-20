/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The public presolver: the input model, the tape and the reduced problem. The
 * workspace lives only during spruce_presolve; recovery needs the tape and the input
 * model alone. */

#include "core/clock.h"
#include "core/model.h"
#include "core/stack.h"
#include "core/workspace.h"
#include "options/options.h"
#include "primitives/primitives.h"
#include "primitives/tape.h"
#include "recover/faces.h"
#include "recover/free.h"
#include "recover/recover.h"
#include "schedule/schedule.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The size of a problem (design §13): nnz(A), nnz(Q) by its upper triangle,
 * nnz(G), the direct cones and their dimension, the affine cones and theirs (rows of
 * G), and the orders of the PSD cones, summed and largest. */
typedef struct
{
    double nonzeros, quadratic_nonzeros, affine_nonzeros;
    double cones, cone_dimension, affine_cones, affine_dimension;
    double psd_order, psd_max_order;
} PfSizes;

struct SprucePresolver
{
    PfOptions options;
    /* Whether the calls run on a pool (design §12.7): the input's nnz(A) + nnz(Q) +
     * nnz(G), or its columns and rows, reach the option parallel_min_nonzeros, and
     * the option threads asks for more than one. Decided once, from the input as
     * given. */
    int32_t threads;
    PfModel original;
    PfTape tape;
    PfScheduleStats stats;
    int32_t rows; /* rows of the workspace: input rows, then generated ones */
    bool presolved, has_reduced;
    PfModel reduced;
    SpruceProblem reduced_view;
    SpruceCone *reduced_cones;
    int32_t n_reduced, m_reduced, g_reduced;
    int64_t nnz_reduced;
    PfSizes reduced_sizes;
    int32_t *col_of, *row_of; /* reduced index -> workspace index */
    int32_t *row_origin;      /* reduced row -> input row, or -1 */
    int32_t *affine_of;       /* reduced coordinate of G -> input coordinate */
    int32_t *direct_of;       /* direct cone of the model -> of the input */
    PfFaceList faces;         /* the proper faces on the tape (design §10) */
    int64_t records[PF_RECORD_KINDS]; /* on the tape, per kind */
    /* R of the reduced problem and the final offsets h_R, which recovery takes w =
     * D(Rx + h_R) from (design §7); kept apart from the reduced problem, which the
     * caller may release. */
    PfCsr factor;
    double *offset;
    /* What the correction of free stationarity reads of the reduced problem (design
     * §10). A request builds it from the reduced problem; spruce_release_reduced
     * builds it here before it frees its source (free_kept), so that a presolve
     * whose caller never asks for the correction pays nothing for it. */
    PfFreeSystem free_system;
    bool free_kept;
};

static SpruceStatus public_status(PfStatus status)
{
    switch (status)
    {
        case PF_OK:
        case PF_REJECTED:
            return SPRUCE_OK;
        case PF_INFEASIBLE:
            return SPRUCE_INFEASIBLE;
        case PF_UNBOUNDED:
            return SPRUCE_UNBOUNDED_OR_INFEASIBLE;
        case PF_INVALID:
            return SPRUCE_INVALID;
        case PF_NO_MEMORY:
            return SPRUCE_NO_MEMORY;
    }
    return SPRUCE_INVALID;
}

/* The threads a presolve of `problem` runs on: 1 below the size gate, else the
 * option's, 0 taken as pf_pool_automatic. The gate takes the longer of the passes
 * over the entries (copy, build, the matrices' emission) and those over the
 * columns and rows (the vectors, tags, renumbering): the nonzeros of A, Q and G,
 * or the columns and rows (design §12.7). */
static int32_t threads_for(const PfOptions *options, const SpruceProblem *problem)
{
    const double nonzeros = (double) (problem->A.nnz > 0 ? problem->A.nnz : 0) +
                            (double) (problem->Q.nnz > 0 ? problem->Q.nnz : 0) +
                            (double) (problem->G.nnz > 0 ? problem->G.nnz : 0);
    const double lines = (double) (problem->n > 0 ? problem->n : 0) +
                         (double) (problem->A.rows > 0 ? problem->A.rows : 0);
    if (nonzeros < options->parallel_min_nonzeros &&
        lines < options->parallel_min_nonzeros)
        return 1;
    const int32_t threads = (int32_t) options->threads;
    return threads > 0 ? threads : pf_pool_automatic();
}

/* The pool of one call, or NULL: one thread, or no threads to be had, which changes
 * nothing but the time. */
static PfPool *open_pool(int32_t threads)
{
    PfPool *pool = NULL;
    if (threads > 1 && pf_pool_create(&pool, threads) != PF_OK) pool = NULL;
    return pool;
}

static SpruceStatus create(const SpruceProblem *problem,
                           const SpruceOptions *options, SprucePresolver **out)
{
    if (!out) return SPRUCE_INVALID;
    *out = NULL;
    SprucePresolver *p = calloc(1, sizeof(SprucePresolver));
    if (!p) return SPRUCE_NO_MEMORY;
    if (options)
        p->options = options->values;
    else
        pf_options_preset(&p->options, SPRUCE_PRESET_IPM);
    p->threads = problem ? threads_for(&p->options, problem) : 1;
    PfPool *pool = open_pool(p->threads);
    const PfStatus status = pf_model_copy_on(&p->original, problem, pool);
    pf_pool_destroy(pool);
    if (status != PF_OK)
    {
        free(p);
        return public_status(status);
    }
    /* The faces name the input's direct cones, of which the copy drops orthants. */
    p->direct_of = malloc((size_t) (problem->n_cones + 1) * sizeof(int32_t));
    if (!p->direct_of)
    {
        pf_model_free(&p->original);
        free(p);
        return SPRUCE_NO_MEMORY;
    }
    pf_faces_direct_of(problem, p->direct_of);
    *out = p;
    return SPRUCE_OK;
}

static void drop_reduced(SprucePresolver *p)
{
    pf_model_free(&p->reduced);
    free(p->reduced_cones);
    p->reduced_cones = NULL;
    p->has_reduced = false;
}

/* The free system is built before its source goes (design §10). Without memory for
 * it the reduced problem stays, and requests build the system from it as before. */
static void release_reduced(void *context)
{
    SprucePresolver *p = context;
    if (!p || !p->has_reduced) return;
    if (pf_free_build(&p->free_system, &p->reduced) != PF_OK) return;
    p->free_kept = true;
    drop_reduced(p);
}

static void clear_results(SprucePresolver *p)
{
    drop_reduced(p);
    pf_tape_free(&p->tape);
    pf_schedule_stats_free(&p->stats);
    free(p->col_of);
    free(p->row_of);
    free(p->row_origin);
    free(p->affine_of);
    p->col_of = p->row_of = p->row_origin = p->affine_of = NULL;
    pf_faces_free(&p->faces);
    memset(p->records, 0, sizeof(p->records));
    pf_csr_destroy(&p->factor);
    free(p->offset);
    p->offset = NULL;
    pf_free_destroy(&p->free_system);
    p->free_kept = false;
    p->presolved = false;
}

/* Crossing bounds or sides make the problem infeasible before any rule runs. */
static PfStatus check_intervals(const PfModel *model, const PfNumerics *nm)
{
    for (int32_t j = 0; j < model->n; ++j)
        if (pf_gt(model->col_lo[j], model->col_hi[j], nm)) return PF_INFEASIBLE;
    for (int32_t i = 0; i < model->m; ++i)
        if (pf_gt(model->row_lo[i], model->row_hi[i], nm)) return PF_INFEASIBLE;
    return PF_OK;
}

/* A copy of the reduced R and of the final offsets, for recovery. */
static PfStatus keep_factor(SprucePresolver *p, const PfWorkspace *ws)
{
    const PfCsr *R = &p->reduced.R;
    if (R->rows == 0) return PF_OK;
    p->offset = malloc((size_t) R->rows * sizeof(double));
    if (!p->offset) return PF_NO_MEMORY;
    memcpy(p->offset, ws->h_R, (size_t) R->rows * sizeof(double));
    return pf_csr_copy(&p->factor, R->rows, R->cols, R->row_start, R->col, R->val,
                       ws->pool);
}

static void add_cones(PfSizes *s, const PfCone *cones, int32_t count, bool affine)
{
    for (int32_t k = 0; k < count; ++k)
    {
        *(affine ? &s->affine_cones : &s->cones) += 1.0;
        *(affine ? &s->affine_dimension : &s->cone_dimension) += cones[k].dim;
        if (cones[k].type != SPRUCE_PSD) continue;
        s->psd_order += cones[k].order;
        s->psd_max_order = pf_max(s->psd_max_order, cones[k].order);
    }
}

/* The sizes of a model: its direct cones are those the copy keeps, orthants being
 * bounds (design §5). */
static PfSizes sizes_of(const PfModel *m)
{
    PfSizes s = {
        (double) m->A.nnz, (double) m->Q.nnz, (double) m->G.nnz, 0, 0, 0, 0, 0, 0};
    add_cones(&s, m->cones, m->n_cones, false);
    add_cones(&s, m->affine, m->n_affine, true);
    return s;
}

/* The proper faces on the tape, placed in the input's cones (PfFaceMap); the map is
 * built only when the tape holds a face. */
static PfStatus keep_faces(SprucePresolver *p, const PfWorkspace *ws)
{
    const PfModel *m = &p->original;
    if (m->n_cones + m->n_affine == 0 || !pf_tape_has_face(&p->tape)) return PF_OK;
    PfFaceMap map;
    PfStatus status = pf_face_map_create(&map, m, p->direct_of, &ws->cones);
    if (status == PF_OK) status = pf_faces_collect(&p->tape, &map, &p->faces);
    pf_face_map_free(&map);
    return status;
}

/* The records on the tape per kind: counted in parts on a pool, the counts added. */
typedef struct
{
    const PfTape *tape;
    int64_t (*records)[PF_RECORD_KINDS]; /* per part */
} Records;

static void count_part(void *context, int64_t begin, int64_t end, int32_t part,
                       int32_t worker)
{
    (void) worker;
    const Records *c = context;
    int64_t *records = c->records[part];
    memset(records, 0, sizeof(c->records[part]));
    for (int64_t r = begin; r < end; ++r)
        if (c->tape->kind[r] < PF_RECORD_KINDS) ++records[c->tape->kind[r]];
}

static PfStatus count_records(SprucePresolver *p, PfPool *pool)
{
    memset(p->records, 0, sizeof(p->records));
    PfRanges ranges;
    pf_pool_ranges(pool, &ranges, p->tape.count, NULL, NULL, 0);
    Records c = {&p->tape, malloc((size_t) ranges.parts * sizeof(*c.records))};
    if (!c.records) return PF_NO_MEMORY;
    pf_pool_for(pool, &ranges, count_part, &c);
    for (int32_t k = 0; k < ranges.parts; ++k)
        for (int kind = 0; kind < PF_RECORD_KINDS; ++kind)
            p->records[kind] += c.records[k][kind];
    free(c.records);
    return PF_OK;
}

/* The input row of each reduced row, -1 for a generated one: in parts on a pool. */
static void origin_part(void *context, int64_t begin, int64_t end, int32_t part,
                        int32_t worker)
{
    (void) part;
    (void) worker;
    SprucePresolver *p = context;
    for (int64_t r = begin; r < end; ++r)
        p->row_origin[r] = p->row_of[r] < p->original.m ? p->row_of[r] : -1;
}

static void origins(SprucePresolver *p, PfPool *pool)
{
    PfRanges ranges;
    pf_pool_ranges(pool, &ranges, p->reduced.m, NULL, NULL, 0);
    pf_pool_for(pool, &ranges, origin_part, p);
}

static PfStatus keep_reduced(SprucePresolver *p, PfWorkspace *ws)
{
    PfStatus status = pf_ws_emit_taking(ws, &p->reduced, &p->col_of, &p->row_of);
    if (status == PF_OK) status = pf_ws_affine_map(ws, &p->affine_of, &p->g_reduced);
    if (status != PF_OK)
    {
        if (p->col_of) pf_model_free(&p->reduced);
        return status;
    }
    const int32_t cones = p->reduced.n_cones + p->reduced.n_affine;
    p->reduced_cones = malloc((size_t) (cones > 0 ? cones : 1) * sizeof(SpruceCone));
    if (!p->reduced_cones)
    {
        pf_model_free(&p->reduced);
        return PF_NO_MEMORY;
    }
    pf_model_view(&p->reduced, &p->reduced_view, p->reduced_cones);
    p->row_origin =
        malloc((size_t) (p->reduced.m > 0 ? p->reduced.m : 1) * sizeof(int32_t));
    if (!p->row_origin)
    {
        free(p->reduced_cones);
        p->reduced_cones = NULL;
        pf_model_free(&p->reduced);
        return PF_NO_MEMORY;
    }
    origins(p, ws->pool);
    status = keep_factor(p, ws);
    if (status == PF_OK) status = keep_faces(p, ws);
    if (status == PF_OK) status = count_records(p, ws->pool);
    if (status != PF_OK)
    {
        free(p->row_origin);
        free(p->reduced_cones);
        p->row_origin = NULL;
        p->reduced_cones = NULL;
        pf_model_free(&p->reduced);
        return status;
    }
    p->rows = ws->m;
    p->n_reduced = p->reduced.n;
    p->m_reduced = p->reduced.m;
    p->nnz_reduced = p->reduced.A.nnz;
    p->reduced_sizes = sizes_of(&p->reduced);
    p->has_reduced = true;
    return PF_OK;
}

static void report(const SprucePresolver *p, PfStatus status)
{
    if (p->options.verbose < 1) return;
    const PfModel *in = &p->original;
    if (status == PF_OK)
        printf(
            "Spruce: %d rows, %d columns, %lld nonzeros -> %d, %d, %lld in %.3f s "
            "(%lld rounds, %lld records)\n",
            in->m, in->n, (long long) in->A.nnz, p->m_reduced, p->n_reduced,
            (long long) p->nnz_reduced, p->stats.seconds,
            (long long) p->stats.rounds, (long long) p->tape.count);
    else
        printf("Spruce: %s\n", spruce_status_string(public_status(status)));
    for (int32_t r = 0; p->options.verbose >= 2 && r < p->stats.n_rules; ++r)
    {
        const PfRuleStats *rule = &p->stats.rules[r];
        if (rule->calls > 0)
            printf("  %-22s calls %6lld  plans %8lld  steps %8lld  rejected %8lld  "
                   "%8.3f s\n",
                   rule->name, (long long) rule->calls, (long long) rule->plans,
                   (long long) rule->steps, (long long) rule->rejected,
                   rule->seconds);
    }
}

static SpruceStatus presolve(SprucePresolver *p)
{
    if (!p) return SPRUCE_INVALID;
    clear_results(p);
    const PfNumerics nm = pf_options_numerics(&p->options);
    PfStatus status = check_intervals(&p->original, &nm);
    PfWorkspace *ws = NULL;
    PfPool *pool = status == PF_OK ? open_pool(p->threads) : NULL;
    if (status == PF_OK)
        status = pf_ws_create_on(&ws, &p->original, &nm, &p->tape, pool);
    if (status == PF_OK) status = pf_restrict_orthants(ws);
    /* Debug builds check the invariants after the build, as after every commit. */
    assert(status != PF_OK || pf_ws_check(ws));
    if (status == PF_OK) status = pf_schedule(ws, &p->options, &p->stats);
    if (status == PF_OK) status = keep_reduced(p, ws);
    pf_ws_destroy(ws);
    pf_pool_destroy(pool);
    p->presolved = status == PF_OK;
    report(p, status);
    return public_status(status);
}

const SpruceProblem *spruce_reduced(const SprucePresolver *p)
{
    return p && p->has_reduced ? &p->reduced_view : NULL;
}

SpruceStatus spruce_reduced_indices(const SprucePresolver *p,
                                    const int32_t **columns, const int32_t **rows)
{
    if (!p || !p->presolved || !columns || !rows) return SPRUCE_INVALID;
    *columns = p->col_of;
    *rows = p->row_origin;
    return SPRUCE_OK;
}

SpruceStatus spruce_reduced_affine_indices(const SprucePresolver *p,
                                           const int32_t **affine_rows)
{
    if (!p || !p->presolved || !affine_rows) return SPRUCE_INVALID;
    *affine_rows = p->affine_of;
    return SPRUCE_OK;
}

SpruceStatus spruce_faces(const SprucePresolver *p, int32_t *count,
                          const SpruceFace **faces)
{
    if (!p || !p->presolved || !count || !faces) return SPRUCE_INVALID;
    *count = p->faces.count;
    *faces = p->faces.faces;
    return SPRUCE_OK;
}

int spruce_version(void)
{
    return SPRUCE_VERSION;
}

void spruce_free(SprucePresolver *p)
{
    if (!p) return;
    clear_results(p);
    pf_model_free(&p->original);
    free(p->direct_of);
    free(p);
}

/* ---- Recovery ----------------------------------------------------------- */

static bool request_valid(const SprucePresolver *p, const SpruceRequest *request,
                          const SprucePointView *in, const SprucePoint *out)
{
    if (!p || !p->presolved || !request || !in || !out ||
        !(request->tolerance >= 0.0) || !isfinite(request->tolerance))
        return false;
    /* affine_z: in the reduced problem's coordinates of G, out in the input's */
    const bool affine = (in->affine_z || p->g_reduced == 0) &&
                        (out->affine_z || p->original.g_coords == 0);
    switch (request->kind)
    {
        case SPRUCE_PRIMAL:
        case SPRUCE_RAY:
            return (in->x || p->n_reduced == 0) && out->x;
        case SPRUCE_PRIMAL_DUAL:
            return (in->x || p->n_reduced == 0) && (in->z || p->n_reduced == 0) &&
                   (in->y || p->m_reduced == 0) && out->x && out->y && out->z &&
                   affine;
        case SPRUCE_FARKAS:
            return (in->z || p->n_reduced == 0) && (in->y || p->m_reduced == 0) &&
                   out->y && out->z && affine;
    }
    return false;
}

/* Copies of the reduced y and z, corrected for free stationarity (design §10). */
static SpruceStatus corrected_point(const SprucePresolver *p,
                                    const PfFreeSystem *system,
                                    const SpruceRequest *request,
                                    const SprucePointView *in, double **y,
                                    double **z)
{
    const int32_t n = p->n_reduced, m = p->m_reduced;
    *y = malloc((size_t) (m > 0 ? m : 1) * sizeof(double));
    *z = malloc((size_t) (n > 0 ? n : 1) * sizeof(double));
    if (!*y || !*z) return SPRUCE_NO_MEMORY;
    if (m > 0) memcpy(*y, in->y, (size_t) m * sizeof(double));
    if (n > 0) memcpy(*z, in->z, (size_t) n * sizeof(double));
    const PfStatus status =
        pf_free_correct(system, &p->factor, p->original.D, in->x, request->tolerance,
                        *y, *z, request->free_report);
    return status == PF_OK ? SPRUCE_OK : SPRUCE_NO_MEMORY;
}

static SpruceStatus recover(const SprucePresolver *p, const SpruceRequest *request,
                            const SprucePointView *in, SprucePoint *out)
{
    if (!request_valid(p, request, in, out)) return SPRUCE_INVALID;
    if (request->free_stationarity && request->free_report)
        memset(request->free_report, 0, sizeof(SpruceFreeReport));
    /* The free system: the one spruce_release_reduced kept, or one built for this
     * request from the reduced problem; recovery writes nothing to the presolver. */
    PfFreeSystem built = {0};
    const PfFreeSystem *system = &p->free_system;
    const bool free_request =
        request->free_stationarity && request->kind == SPRUCE_PRIMAL_DUAL;
    double build_seconds = 0.0;
    if (free_request && !p->free_kept)
    {
        const double start = pf_seconds();
        if (pf_free_build(&built, &p->reduced) != PF_OK) return SPRUCE_NO_MEMORY;
        build_seconds = pf_seconds() - start;
        system = &built;
    }
    const bool correct = free_request && system->n_free > 0;
    double *in_y = NULL, *in_z = NULL; /* the corrected reduced y and z */
    const int32_t n = p->original.n, m = p->original.m;
    const int32_t g = p->original.g_coords;
    const bool multipliers =
        request->kind == SPRUCE_PRIMAL_DUAL || request->kind == SPRUCE_FARKAS;
    double *x = calloc((size_t) (n > 0 ? n : 1), sizeof(double));
    double *y = calloc((size_t) (p->rows > 0 ? p->rows : 1), sizeof(double));
    double *z = calloc((size_t) (n > 0 ? n : 1), sizeof(double));
    /* affine_z over every coordinate of G, replayed as y is (design §10) */
    double *affine_z =
        multipliers && g > 0 ? calloc((size_t) g, sizeof(double)) : NULL;
    const bool factor = request->kind == SPRUCE_PRIMAL_DUAL && p->factor.rows > 0;
    double *w = factor ? malloc((size_t) p->factor.rows * sizeof(double)) : NULL;
    /* pf_return_z's: the derived z and the magnitudes of its terms */
    const bool returned = request->kind == SPRUCE_PRIMAL_DUAL;
    double *work =
        returned ? malloc((size_t) (n > 0 ? 2 * n : 1) * sizeof(double)) : NULL;
    SpruceStatus status = SPRUCE_NO_MEMORY;
    if (!x || !y || !z || (multipliers && g > 0 && !affine_z) || (factor && !w) ||
        (returned && !work))
        goto done;
    if (factor) pf_factor_point(&p->factor, p->original.D, p->offset, in->x, w);
    if (correct && (status = corrected_point(p, system, request, in, &in_y,
                                             &in_z)) != SPRUCE_OK)
        goto done;
    /* the report's time is the request's: the build counts */
    if (correct && request->free_report)
        request->free_report->seconds += build_seconds;
    const double *reduced_y = correct ? in_y : in->y;
    const double *reduced_z = correct ? in_z : in->z;
    for (int32_t k = 0; k < p->n_reduced; ++k)
    {
        if (in->x) x[p->col_of[k]] = in->x[k];
        if (reduced_z) z[p->col_of[k]] = reduced_z[k];
    }
    for (int32_t r = 0; reduced_y && r < p->m_reduced; ++r)
        y[p->row_of[r]] = reduced_y[r];
    for (int32_t r = 0; affine_z && r < p->g_reduced; ++r)
        affine_z[p->affine_of[r]] = in->affine_z[r];
    PfRecoverState state = {.kind = request->kind,
                            .tolerance = request->tolerance,
                            .x = x,
                            .y = y,
                            .z = z,
                            .w = w,
                            .affine_z = affine_z};
    const PfStatus replayed = pf_replay(&p->tape, &state, request->face_normals);
    /* An inverse that could not meet the request at its tolerance (a repair that
     * finds no multiplier, design §10) fails the recovery; a record that does not
     * support it makes it unavailable. */
    status = state.failed ? SPRUCE_NUMERICAL : SPRUCE_UNAVAILABLE;
    if (state.failed || replayed != PF_OK) goto done;
    if (multipliers)
    {
        pf_return_z(&p->original, request->kind, request->tolerance, x, y, affine_z,
                    z, work);
        memcpy(out->y, y, (size_t) m * sizeof(double));
        memcpy(out->z, z, (size_t) n * sizeof(double));
        if (g > 0) memcpy(out->affine_z, affine_z, (size_t) g * sizeof(double));
    }
    if (request->kind != SPRUCE_FARKAS)
        memcpy(out->x, x, (size_t) n * sizeof(double));
    status = SPRUCE_OK;
done:
    free(x);
    free(y);
    free(z);
    free(affine_z);
    free(w);
    free(work);
    free(in_y);
    free(in_z);
    pf_free_destroy(&built);
    return status;
}

/* ---- Statistics ----------------------------------------------------------------
 */

static bool rule_stat(const PfScheduleStats *stats, const char *key, double *value)
{
    const char *dot = strchr(key, '.');
    if (!dot) return false;
    for (int32_t r = 0; r < stats->n_rules; ++r)
    {
        const PfRuleStats *rule = &stats->rules[r];
        if (strlen(rule->name) != (size_t) (dot - key) ||
            strncmp(rule->name, key, (size_t) (dot - key)) != 0)
            continue;
        const char *field = dot + 1;
        if (strcmp(field, "calls") == 0)
            *value = (double) rule->calls;
        else if (strcmp(field, "plans") == 0)
            *value = (double) rule->plans;
        else if (strcmp(field, "steps") == 0)
            *value = (double) rule->steps;
        else if (strcmp(field, "rejected") == 0)
            *value = (double) rule->rejected;
        else if (strcmp(field, "nonzeros") == 0)
            *value = (double) rule->nonzeros;
        else if (strcmp(field, "seconds") == 0)
            *value = rule->seconds;
        else
            return false;
        return true;
    }
    return false;
}

/* "<primitive>.records": the records of a primitive on the tape, its commits. */
static bool primitive_stat(const SprucePresolver *p, const char *key, double *value)
{
    const char *dot = strchr(key, '.');
    if (!dot || strcmp(dot + 1, "records") != 0) return false;
    for (int kind = 0; kind < PF_RECORD_KINDS; ++kind)
    {
        const char *name = pf_record_ops((PfRecordKind) kind)->name;
        if (pf_record_ops((PfRecordKind) kind)->capabilities == 0 ||
            strlen(name) != (size_t) (dot - key) ||
            strncmp(name, key, (size_t) (dot - key)) != 0)
            continue;
        *value = (double) p->records[kind];
        return true;
    }
    return false;
}

/* A size of design §13 by key, for the input or, with the prefix reduced_, the
 * reduced problem. */
static bool size_stat(const SprucePresolver *p, const char *key, double *value)
{
    const char *prefix = "reduced_";
    const bool reduced = strncmp(key, prefix, strlen(prefix)) == 0;
    const PfSizes s = reduced ? p->reduced_sizes : sizes_of(&p->original);
    const char *name = reduced ? key + strlen(prefix) : key;
    const struct
    {
        const char *key;
        double value;
    } sizes[] = {
        {"quadratic_nonzeros", s.quadratic_nonzeros},
        {"affine_nonzeros", s.affine_nonzeros},
        {"cones", s.cones},
        {"cone_dimension", s.cone_dimension},
        {"affine_cones", s.affine_cones},
        {"affine_dimension", s.affine_dimension},
        {"psd_order", s.psd_order},
        {"psd_max_order", s.psd_max_order},
    };
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); ++k)
        if (strcmp(sizes[k].key, name) == 0)
        {
            *value = sizes[k].value;
            return true;
        }
    return false;
}

/* ---- Entry points ------------------------------------------------------- */

/* The calls that work run on a stack placed by pf_on_stack (design §12.8). */

typedef struct
{
    const SpruceProblem *problem;
    const SpruceOptions *options;
    SprucePresolver **out;
    SpruceStatus status;
} CreateCall;

static void create_call(void *context)
{
    CreateCall *call = context;
    call->status = create(call->problem, call->options, call->out);
}

SpruceStatus spruce_create(const SpruceProblem *problem,
                           const SpruceOptions *options, SprucePresolver **out)
{
    CreateCall call = {problem, options, out, SPRUCE_OK};
    pf_on_stack(create_call, &call);
    return call.status;
}

void spruce_release_reduced(SprucePresolver *p)
{
    pf_on_stack(release_reduced, p);
}

typedef struct
{
    SprucePresolver *p;
    SpruceStatus status;
} PresolveCall;

static void presolve_call(void *context)
{
    PresolveCall *call = context;
    call->status = presolve(call->p);
}

SpruceStatus spruce_presolve(SprucePresolver *p)
{
    PresolveCall call = {p, SPRUCE_OK};
    pf_on_stack(presolve_call, &call);
    return call.status;
}

typedef struct
{
    const SprucePresolver *p;
    const SpruceRequest *request;
    const SprucePointView *in;
    SprucePoint *out;
    SpruceStatus status;
} RecoverCall;

static void recover_call(void *context)
{
    RecoverCall *call = context;
    call->status = recover(call->p, call->request, call->in, call->out);
}

SpruceStatus spruce_recover(const SprucePresolver *p, const SpruceRequest *request,
                            const SprucePointView *in, SprucePoint *out)
{
    RecoverCall call = {p, request, in, out, SPRUCE_OK};
    pf_on_stack(recover_call, &call);
    return call.status;
}

SpruceStatus spruce_stat(const SprucePresolver *p, const char *key, double *value)
{
    if (!p || !key || !value) return SPRUCE_INVALID;
    const struct
    {
        const char *key;
        double value;
    } plain[] = {
        {"rows", p->original.m},
        {"columns", p->original.n},
        {"nonzeros", (double) p->original.A.nnz},
        {"reduced_rows", p->m_reduced},
        {"reduced_columns", p->n_reduced},
        {"reduced_nonzeros", (double) p->nnz_reduced},
        {"seconds", p->stats.seconds},
        {"rounds", (double) p->stats.rounds},
        {"records", (double) p->tape.count},
        {"faces", (double) p->faces.count},
        {"support_tests", (double) p->stats.support.tests},
    };
    for (size_t k = 0; k < sizeof(plain) / sizeof(plain[0]); ++k)
        if (strcmp(plain[k].key, key) == 0)
        {
            *value = plain[k].value;
            return SPRUCE_OK;
        }
    if (size_stat(p, key, value) || primitive_stat(p, key, value)) return SPRUCE_OK;
    return rule_stat(&p->stats, key, value) ? SPRUCE_OK : SPRUCE_INVALID;
}

const char *spruce_status_string(SpruceStatus status)
{
    switch (status)
    {
        case SPRUCE_OK:
            return "ok";
        case SPRUCE_INFEASIBLE:
            return "infeasible";
        case SPRUCE_UNBOUNDED_OR_INFEASIBLE:
            return "unbounded or infeasible";
        case SPRUCE_INVALID:
            return "invalid argument";
        case SPRUCE_NO_MEMORY:
            return "out of memory";
        case SPRUCE_UNAVAILABLE:
            return "recovery unavailable";
        case SPRUCE_NUMERICAL:
            return "numerical difficulty";
    }
    return "unknown status";
}
