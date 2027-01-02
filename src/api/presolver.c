/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The public presolver: the input model, the stages that reduced it (stage.h) and
 * the reduced problem. The workspace lives only during spruce_presolve; recovery
 * needs what the stages kept and the input model alone. */

#include "batch/batch.h"
#include "core/clock.h"
#include "core/model.h"
#include "core/stack.h"
#include "options/options.h"
#include "primitives/primitives.h"
#include "recover/faces.h"
#include "recover/free.h"
#include "recover/recover.h"
#include "schedule/schedule.h"
#include "stage.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The size of a problem: nnz(A), nnz(Q) by its upper triangle, nnz(G), the direct
 * cones and their dimension, the affine cones and theirs (rows of G), and the orders
 * of the PSD cones, summed and largest. */
typedef struct
{
    double nonzeros, quadratic_nonzeros, affine_nonzeros;
    double cones, cone_dimension, affine_cones, affine_dimension;
    double psd_order, psd_max_order;
} SpSizes;

enum
{
    STAGES_MOST = 2 /* the batch stage (batch.h), if it takes the problem, and the
                       workspace's */
};

struct SprucePresolver
{
    SpOptions options;
    /* Whether the calls run on a pool: the input's nnz(A) + nnz(Q) + nnz(G), or its
     * columns and rows, reach the option parallel_min_nonzeros, and the option
     * threads asks for more than one. Decided once, from the input as given. */
    int32_t threads;
    SpModel original;
    int32_t *direct_of; /* direct cone of the model -> of the input */
    SpStage stage[STAGES_MOST];
    int32_t stages;        /* that ran, and left what the next one took */
    SpScheduleStats stats; /* of all stages */
    SpBatchStats batch;
    bool presolved, has_reduced;
    SpModel reduced;
    SpruceProblem reduced_view;
    SpruceCone *reduced_cones;
    int64_t nnz_reduced;
    SpSizes reduced_sizes;
    int32_t *row_origin; /* reduced row -> input row, or -1 */
    int32_t *col_origin; /* reduced column -> input column; NULL after one stage,
                            which holds it */
    /* What the correction of free stationarity reads of the reduced problem. A
     * request builds it from the reduced problem; spruce_release_reduced builds it
     * here before it frees its source (free_kept), so that a presolve whose caller
     * never asks for the correction pays nothing for it. */
    SpFreeSystem free_system;
    bool free_kept;
};

/* The stage that left the reduced problem; before a presolve, one that is zero. */
static const SpStage *last_stage(const SprucePresolver *p)
{
    return &p->stage[p->stages > 0 ? p->stages - 1 : 0];
}

static int64_t records_of(const SprucePresolver *p)
{
    int64_t records = 0;
    for (int32_t s = 0; s < p->stages; ++s) records += p->stage[s].tape.count;
    return records;
}

static SpruceStatus public_status(SpStatus status)
{
    switch (status)
    {
        case SP_OK:
        case SP_REJECTED:
            return SPRUCE_OK;
        case SP_INFEASIBLE:
            return SPRUCE_INFEASIBLE;
        case SP_UNBOUNDED:
            return SPRUCE_UNBOUNDED_OR_INFEASIBLE;
        case SP_INVALID:
            return SPRUCE_INVALID;
        case SP_NO_MEMORY:
            return SPRUCE_NO_MEMORY;
    }
    return SPRUCE_INVALID;
}

/* The threads a presolve of `problem` runs on: 1 below the size gate, else the
 * option's, 0 taken as sp_pool_automatic. The gate takes the longer of the passes
 * over the entries (copy, build, the matrices' emission) and those over the
 * columns and rows (the vectors, tags, renumbering): the nonzeros of A, Q and G,
 * or the columns and rows. */
static int32_t threads_for(const SpOptions *options, const SpruceProblem *problem)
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
    return threads > 0 ? threads
                       : sp_pool_automatic((int32_t) options->threads_automatic_max);
}

/* The pool of one call, or NULL: one thread, or no threads to be had, which changes
 * nothing but the time. */
static SpPool *open_pool(int32_t threads)
{
    SpPool *pool = NULL;
    if (threads > 1 && sp_pool_create(&pool, threads) != SP_OK) pool = NULL;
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
        sp_options_preset(&p->options, SPRUCE_PRESET_IPM);
    p->threads = problem ? threads_for(&p->options, problem) : 1;
    SpPool *pool = open_pool(p->threads);
    const SpStatus status = sp_model_copy_on(&p->original, problem, pool);
    sp_pool_destroy(pool);
    if (status != SP_OK)
    {
        free(p);
        return public_status(status);
    }
    /* The faces name the input's direct cones, of which the copy drops orthants. */
    p->direct_of = malloc((size_t) (problem->n_cones + 1) * sizeof(int32_t));
    if (!p->direct_of)
    {
        sp_model_free(&p->original);
        free(p);
        return SPRUCE_NO_MEMORY;
    }
    sp_faces_direct_of(problem, p->direct_of);
    *out = p;
    return SPRUCE_OK;
}

static void drop_reduced(SprucePresolver *p)
{
    sp_model_free(&p->reduced);
    free(p->reduced_cones);
    p->reduced_cones = NULL;
    p->has_reduced = false;
}

/* The free system is built before its source goes. Without memory for it the
 * reduced problem stays, and requests build the system from it. */
static void release_reduced(void *context)
{
    SprucePresolver *p = context;
    if (!p || !p->has_reduced) return;
    if (sp_free_build(&p->free_system, &p->reduced) != SP_OK) return;
    p->free_kept = true;
    drop_reduced(p);
}

static void clear_results(SprucePresolver *p)
{
    drop_reduced(p);
    for (int s = 0; s < STAGES_MOST; ++s) sp_stage_free(&p->stage[s]);
    p->stages = 0;
    sp_schedule_stats_free(&p->stats);
    memset(&p->batch, 0, sizeof(p->batch));
    free(p->row_origin);
    free(p->col_origin);
    p->row_origin = p->col_origin = NULL;
    sp_free_destroy(&p->free_system);
    p->free_kept = false;
    p->presolved = false;
}

/* Crossing bounds or sides make the problem infeasible before any rule runs. */
static SpStatus check_intervals(const SpModel *model, const SpNumerics *nm)
{
    for (int32_t j = 0; j < model->n; ++j)
        if (sp_gt(model->col_lo[j], model->col_hi[j], nm)) return SP_INFEASIBLE;
    for (int32_t i = 0; i < model->m; ++i)
        if (sp_gt(model->row_lo[i], model->row_hi[i], nm)) return SP_INFEASIBLE;
    return SP_OK;
}

static void add_cones(SpSizes *s, const SpCone *cones, int32_t count, bool affine)
{
    for (int32_t k = 0; k < count; ++k)
    {
        *(affine ? &s->affine_cones : &s->cones) += 1.0;
        *(affine ? &s->affine_dimension : &s->cone_dimension) += cones[k].dim;
        if (cones[k].type != SPRUCE_PSD) continue;
        s->psd_order += cones[k].order;
        s->psd_max_order = sp_max(s->psd_max_order, cones[k].order);
    }
}

/* The sizes of a model: its direct cones are those the copy keeps, orthants being
 * bounds. */
static SpSizes sizes_of(const SpModel *m)
{
    SpSizes s = {
        (double) m->A.nnz, (double) m->Q.nnz, (double) m->G.nnz, 0, 0, 0, 0, 0, 0};
    add_cones(&s, m->cones, m->n_cones, false);
    add_cones(&s, m->affine, m->n_affine, true);
    return s;
}

/* The input row of each reduced row, -1 for a generated one, and the input column of
 * each reduced column, through the stages: in parts on a pool. */
static void row_part(void *context, int64_t begin, int64_t end, int32_t part,
                     int32_t worker)
{
    (void) part;
    (void) worker;
    SprucePresolver *p = context;
    for (int64_t r = begin; r < end; ++r)
        p->row_origin[r] = sp_stages_row(p->stage, p->stages, (int32_t) r);
}

static void col_part(void *context, int64_t begin, int64_t end, int32_t part,
                     int32_t worker)
{
    (void) part;
    (void) worker;
    SprucePresolver *p = context;
    for (int64_t k = begin; k < end; ++k)
        p->col_origin[k] = sp_stages_col(p->stage, p->stages, (int32_t) k);
}

static SpStatus origins(SprucePresolver *p, SpPool *pool)
{
    const int32_t n = p->reduced.n, m = p->reduced.m;
    p->row_origin = malloc((size_t) (m > 0 ? m : 1) * sizeof(int32_t));
    if (!p->row_origin) return SP_NO_MEMORY;
    SpRanges ranges;
    sp_pool_ranges(pool, &ranges, m, NULL, NULL, 0);
    sp_pool_for(pool, &ranges, row_part, p);
    if (p->stages < 2) return SP_OK;
    p->col_origin = malloc((size_t) (n > 0 ? n : 1) * sizeof(int32_t));
    if (!p->col_origin) return SP_NO_MEMORY;
    sp_pool_ranges(pool, &ranges, n, NULL, NULL, 0);
    sp_pool_for(pool, &ranges, col_part, p);
    return SP_OK;
}

/* The reduced problem that the last stage left, as the caller sees it. */
static SpStatus keep_reduced(SprucePresolver *p, SpPool *pool)
{
    const int32_t cones = p->reduced.n_cones + p->reduced.n_affine;
    p->reduced_cones = malloc((size_t) (cones > 0 ? cones : 1) * sizeof(SpruceCone));
    if (!p->reduced_cones || origins(p, pool) != SP_OK)
    {
        drop_reduced(p);
        return SP_NO_MEMORY;
    }
    sp_model_view(&p->reduced, &p->reduced_view, p->reduced_cones);
    p->nnz_reduced = p->reduced.A.nnz;
    p->reduced_sizes = sizes_of(&p->reduced);
    p->has_reduced = true;
    return SP_OK;
}

static void report(const SprucePresolver *p, SpStatus status)
{
    if (p->options.verbose < 1) return;
    const SpModel *in = &p->original;
    if (status == SP_OK)
        printf(
            "Spruce: %d rows, %d columns, %lld nonzeros -> %d, %d, %lld in %.3f s "
            "(%lld rounds, %lld records)\n",
            in->m, in->n, (long long) in->A.nnz, last_stage(p)->m_left,
            last_stage(p)->n_left, (long long) p->nnz_reduced, p->stats.seconds,
            (long long) p->stats.rounds, (long long) records_of(p));
    else
        printf("Spruce: %s\n", spruce_status_string(public_status(status)));
    if (p->options.verbose >= 2 && p->batch.rounds > 0)
        printf(
            "  batch stage: %lld rows, %lld columns, %lld nonzeros left in %.3f s "
            "(%lld rounds)\n",
            (long long) p->batch.rows, (long long) p->batch.cols,
            (long long) p->batch.entries, p->batch.seconds,
            (long long) p->batch.rounds);
    for (int32_t r = 0; p->options.verbose >= 2 && r < p->stats.n_rules; ++r)
    {
        const SpRuleStats *rule = &p->stats.rules[r];
        if (rule->calls > 0)
            printf("  %-22s calls %6lld  plans %8lld  steps %8lld  rejected %8lld  "
                   "%8.3f s\n",
                   rule->name, (long long) rule->calls, (long long) rule->plans,
                   (long long) rule->steps, (long long) rule->rejected,
                   rule->seconds);
    }
}

/* The stages, each on what the one before it left. The workspace stage reduces any
 * problem by itself: it takes the input when the batch stage takes none, finds
 * nothing, or has no memory. What the batch stage leaves is needed only until the
 * workspace stage has run. */
static SpStatus run_stages(SprucePresolver *p, SpPool *pool)
{
    SpOptions options = p->options;
    const SpModel *input = &p->original;
    SpModel between = {0};
    SpStatus status = SP_REJECTED;
    if (sp_batch_takes(input, &options))
    {
        status =
            sp_batch_run(&p->stage[0], input, &options, pool, &p->batch, &between);
        options.time_limit = sp_max(options.time_limit - p->batch.seconds, 0.0);
    }
    if (status == SP_OK)
    {
        input = &between;
        p->stages = 1;
    }
    if (status == SP_OK || status == SP_REJECTED || status == SP_NO_MEMORY)
    {
        status =
            sp_stage_run(&p->stage[p->stages], input, p->direct_of, &options,
                         sp_batch_settled(&p->batch), pool, &p->stats, &p->reduced);
        ++p->stages;
    }
    sp_batch_count(&p->batch, &p->stats);
    sp_model_free(&between);
    return status;
}

static SpruceStatus presolve(SprucePresolver *p)
{
    if (!p) return SPRUCE_INVALID;
    clear_results(p);
    const SpNumerics nm = sp_options_numerics(&p->options);
    SpStatus status = check_intervals(&p->original, &nm);
    SpPool *pool = status == SP_OK ? open_pool(p->threads) : NULL;
    if (status == SP_OK) status = run_stages(p, pool);
    if (status == SP_OK) status = keep_reduced(p, pool);
    sp_pool_destroy(pool);
    p->presolved = status == SP_OK;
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
    *columns = p->col_origin ? p->col_origin : last_stage(p)->col_of;
    *rows = p->row_origin;
    return SPRUCE_OK;
}

SpruceStatus spruce_reduced_affine_indices(const SprucePresolver *p,
                                           const int32_t **affine_rows)
{
    if (!p || !p->presolved || !affine_rows) return SPRUCE_INVALID;
    *affine_rows = last_stage(p)->affine_of;
    return SPRUCE_OK;
}

SpruceStatus spruce_faces(const SprucePresolver *p, int32_t *count,
                          const SpruceFace **faces)
{
    if (!p || !p->presolved || !count || !faces) return SPRUCE_INVALID;
    *count = last_stage(p)->faces.count;
    *faces = last_stage(p)->faces.faces;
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
    sp_model_free(&p->original);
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
    const SpStage *s = last_stage(p);
    const bool affine = (in->affine_z || s->g_left == 0) &&
                        (out->affine_z || p->original.g_coords == 0);
    switch (request->kind)
    {
        case SPRUCE_PRIMAL:
        case SPRUCE_RAY:
            return (in->x || s->n_left == 0) && out->x;
        case SPRUCE_PRIMAL_DUAL:
            return (in->x || s->n_left == 0) && (in->z || s->n_left == 0) &&
                   (in->y || s->m_left == 0) && out->x && out->y && out->z && affine;
        case SPRUCE_FARKAS:
            return (in->z || s->n_left == 0) && (in->y || s->m_left == 0) &&
                   out->y && out->z && affine;
    }
    return false;
}

/* Copies of the reduced y and z, corrected for free stationarity. */
static SpruceStatus corrected_point(const SprucePresolver *p,
                                    const SpFreeSystem *system,
                                    const SpruceRequest *request,
                                    const SprucePointView *in, double **y,
                                    double **z)
{
    const int32_t n = last_stage(p)->n_left, m = last_stage(p)->m_left;
    *y = malloc((size_t) (m > 0 ? m : 1) * sizeof(double));
    *z = malloc((size_t) (n > 0 ? n : 1) * sizeof(double));
    if (!*y || !*z) return SPRUCE_NO_MEMORY;
    if (m > 0) memcpy(*y, in->y, (size_t) m * sizeof(double));
    if (n > 0) memcpy(*z, in->z, (size_t) n * sizeof(double));
    const SpNumerics nm = sp_options_numerics(&p->options);
    const SpStatus status =
        sp_free_correct(system, &nm, &last_stage(p)->factor, p->original.D, in->x,
                        request->tolerance, *y, *z, request->free_report);
    return status == SP_OK ? SPRUCE_OK : SPRUCE_NO_MEMORY;
}

static SpruceStatus recover(const SprucePresolver *p, const SpruceRequest *request,
                            const SprucePointView *in, SprucePoint *out)
{
    if (!request_valid(p, request, in, out)) return SPRUCE_INVALID;
    if (request->free_stationarity && request->free_report)
        memset(request->free_report, 0, sizeof(SpruceFreeReport));
    /* The free system: the one spruce_release_reduced kept, or one built for this
     * request from the reduced problem; recovery writes nothing to the presolver. */
    SpFreeSystem built = {0};
    const SpFreeSystem *system = &p->free_system;
    const bool free_request =
        request->free_stationarity && request->kind == SPRUCE_PRIMAL_DUAL;
    double build_seconds = 0.0;
    if (free_request && !p->free_kept)
    {
        const double start = sp_seconds();
        if (sp_free_build(&built, &p->reduced) != SP_OK) return SPRUCE_NO_MEMORY;
        build_seconds = sp_seconds() - start;
        system = &built;
    }
    const bool correct = free_request && system->n_free > 0;
    const int32_t n = p->original.n, m = p->original.m;
    const int32_t g = p->original.g_coords;
    const bool multipliers =
        request->kind == SPRUCE_PRIMAL_DUAL || request->kind == SPRUCE_FARKAS;
    /* sp_return_z's: the derived z and the magnitudes of its terms */
    const bool returned = request->kind == SPRUCE_PRIMAL_DUAL;
    double *work =
        returned ? malloc((size_t) (n > 0 ? 2 * n : 1) * sizeof(double)) : NULL;
    double *in_y = NULL, *in_z = NULL; /* the corrected reduced y and z */
    SprucePointView reduced = *in;
    SpPoint point = {0};
    SpruceStatus status = returned && !work ? SPRUCE_NO_MEMORY : SPRUCE_OK;
    if (status == SPRUCE_OK && correct)
    {
        status = corrected_point(p, system, request, in, &in_y, &in_z);
        reduced.y = in_y;
        reduced.z = in_z;
        /* the report's time is the request's: the build counts */
        if (status == SPRUCE_OK && request->free_report)
            request->free_report->seconds += build_seconds;
    }
    if (status == SPRUCE_OK)
        status = sp_stages_recover(p->stage, p->stages, request, &reduced, &point);
    if (status == SPRUCE_OK && multipliers)
    {
        sp_return_z(&p->original, request->kind, request->tolerance, point.x,
                    point.y, point.affine_z, point.z, work);
        memcpy(out->y, point.y, (size_t) m * sizeof(double));
        memcpy(out->z, point.z, (size_t) n * sizeof(double));
        if (g > 0)
            memcpy(out->affine_z, point.affine_z, (size_t) g * sizeof(double));
    }
    if (status == SPRUCE_OK && request->kind != SPRUCE_FARKAS)
        memcpy(out->x, point.x, (size_t) n * sizeof(double));
    sp_point_free(&point);
    free(work);
    free(in_y);
    free(in_z);
    sp_free_destroy(&built);
    return status;
}

/* ---- Statistics --------------------------------------------------------- */

static bool rule_stat(const SpScheduleStats *stats, const char *key, double *value)
{
    const char *dot = strchr(key, '.');
    if (!dot) return false;
    for (int32_t r = 0; r < stats->n_rules; ++r)
    {
        const SpRuleStats *rule = &stats->rules[r];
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
    for (int kind = 0; kind < SP_RECORD_KINDS; ++kind)
    {
        const char *name = sp_record_ops((SpRecordKind) kind)->name;
        if (sp_record_ops((SpRecordKind) kind)->capabilities == 0 ||
            strlen(name) != (size_t) (dot - key) ||
            strncmp(name, key, (size_t) (dot - key)) != 0)
            continue;
        *value = 0.0;
        for (int32_t s = 0; s < p->stages; ++s)
            *value += (double) p->stage[s].records[kind];
        return true;
    }
    return false;
}

/* A size of the problem (SpSizes) by key, for the input or, with the prefix
 * reduced_, the reduced problem. */
static bool size_stat(const SprucePresolver *p, const char *key, double *value)
{
    const char *prefix = "reduced_";
    const bool reduced = strncmp(key, prefix, strlen(prefix)) == 0;
    const SpSizes s = reduced ? p->reduced_sizes : sizes_of(&p->original);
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

/* The calls that work run on a stack placed by sp_on_stack. */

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
    sp_on_stack(create_call, &call);
    return call.status;
}

void spruce_release_reduced(SprucePresolver *p)
{
    sp_on_stack(release_reduced, p);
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
    sp_on_stack(presolve_call, &call);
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
    sp_on_stack(recover_call, &call);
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
        {"reduced_rows", last_stage(p)->m_left},
        {"reduced_columns", last_stage(p)->n_left},
        {"reduced_nonzeros", (double) p->nnz_reduced},
        {"seconds", p->stats.seconds},
        {"rounds", (double) p->stats.rounds},
        {"records", (double) records_of(p)},
        {"faces", (double) last_stage(p)->faces.count},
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
