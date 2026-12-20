/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* PreFOS 2: a presolver for linear, quadratic and conic optimization problems.
 *
 *   minimize    ½ x'Qx + ½ (Rx)'D(Rx) + c'x + c0
 *   subject to  row_lower <= Ax <= row_upper
 *               col_lower <=  x <= col_upper
 *               x[cone k] in K_k                (direct cones, disjoint column sets)
 *               Gx + h in K_G                    (affine cones)
 *
 * Dual convention: grad f(x) + A'y + z + G'affine_z = 0, where y is a normal to the
 * row interval at Ax, z a normal to the variable domain at x, and -affine_z lies in
 * the dual of K_G. Thus y_i <= 0 when row i is at its lower side and y_i >= 0 at its
 * upper side; the same holds for z_j and the bounds of column j; and -z restricted
 * to a direct cone lies in its dual cone. See docs/design.md. */

#ifndef PREFOS_H
#define PREFOS_H

#include <stdbool.h>
#include <stdint.h>

#if defined(_WIN32) && defined(PREFOS_SHARED)
#if defined(PREFOS_BUILDING)
#define PREFOS_API __declspec(dllexport)
#else
#define PREFOS_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define PREFOS_API __attribute__((visibility("default")))
#else
#define PREFOS_API
#endif

#define PREFOS_VERSION_MAJOR 2
#define PREFOS_VERSION_MINOR 0
#define PREFOS_VERSION_PATCH 0
#define PREFOS_VERSION                                                              \
    (10000 * PREFOS_VERSION_MAJOR + 100 * PREFOS_VERSION_MINOR +                    \
     PREFOS_VERSION_PATCH)

#ifdef __cplusplus
extern "C"
{
#endif

    /* PREFOS_VERSION of the library; compare with the header's to catch a mismatch.
     */
    PREFOS_API int prefos_version(void);

    typedef enum
    {
        PREFOS_OK = 0,
        PREFOS_INFEASIBLE,              /* presolve proved the problem infeasible */
        PREFOS_UNBOUNDED_OR_INFEASIBLE, /* presolve found an improving ray */
        PREFOS_INVALID,                 /* invalid argument or model */
        PREFOS_NO_MEMORY,
        PREFOS_UNAVAILABLE, /* the reductions do not support the requested recovery
                             */
        PREFOS_NUMERICAL    /* recovery could not meet the requested tolerance */
    } PreFOSStatus;

    /* ---- Problem data
     * ------------------------------------------------------------------ */

    /* Compressed sparse rows. Columns within a row may come in any order; duplicates
     * are invalid. A matrix with rows = 0 is absent: its other fields are then
     * ignored and its pointers may be NULL. A present matrix has `cols` equal to the
     * problem's n. */
    typedef struct
    {
        int32_t rows, cols;
        int64_t nnz;
        const int64_t *row_start; /* rows + 1 */
        const int32_t *col;
        const double *val;
    } PreFOSSparse;

    typedef enum
    {
        PREFOS_NONNEGATIVE = 0, /* x >= 0 */
        PREFOS_SOC,             /* (t, x):    ||x|| <= t */
        PREFOS_RSOC,            /* (u, v, x): ||x||^2 <= 2uv, u >= 0, v >= 0 */
        PREFOS_PSD, /* svec(X), X positive semidefinite (row-major lower triangle,
                       off-diagonal entries scaled by sqrt(2)) */
        PREFOS_EXP, /* (x, y, z): y exp(x / y) <= z, y > 0, or x <= 0, y = 0, z >= 0
                     */
        PREFOS_POW  /* (x, y, z): x^alpha y^(1 - alpha) >= |z|, x >= 0, y >= 0 */
    } PreFOSConeType;

    typedef struct
    {
        PreFOSConeType type;
        int32_t dim;
        int32_t order; /* PSD: matrix order, with dim = order (order + 1) / 2 */
        double alpha;  /* POW: exponent in (0, 1) */
        const int32_t
            *index; /* direct cones: member columns in cone order; affine: NULL */
    } PreFOSCone;

    /* Bounds are given for every column; members of a direct cone other than the
     * nonnegative orthant must have bounds (-inf, inf). A nonnegative cone is
     * equivalent to zero lower bounds (its members keep their bounds, raised to
     * zero). The number of constraints is A.rows. Q, R, D, cones, G and h are
     * optional. */
    typedef struct
    {
        int32_t n;
        PreFOSSparse A;
        const double *row_lower, *row_upper; /* +-INFINITY for absent sides */
        const double *col_lower, *col_upper;
        const double *c;
        double c0;
        PreFOSSparse Q;  /* n x n, symmetric, given by its upper triangle */
        PreFOSSparse R;  /* k x n */
        const double *D; /* k finite weights of either sign */
        int32_t n_cones;
        const PreFOSCone *cones;
        PreFOSSparse G; /* rows grouped by affine cone, in the order of `affine` */
        const double *h;
        int32_t n_affine;
        const PreFOSCone *affine;
    } PreFOSProblem;

    /* ---- Options
     * ------------------------------------------------------------------------ */

    typedef enum
    {
        PREFOS_PRESET_IPM = 0,    /* interior-point solvers */
        PREFOS_PRESET_FIRST_ORDER /* first-order solvers */
    } PreFOSPreset;

    typedef struct PreFOSOptions PreFOSOptions;

    PREFOS_API PreFOSOptions *prefos_options_create(PreFOSPreset preset);
    PREFOS_API PreFOSStatus prefos_options_set(PreFOSOptions *options,
                                               const char *key, double value);
    PREFOS_API PreFOSStatus prefos_options_get(const PreFOSOptions *options,
                                               const char *key, double *value);
    PREFOS_API void prefos_options_free(PreFOSOptions *options);

    /* ---- Presolve
     * ----------------------------------------------------------------------- */

    typedef struct PreFOSPresolver PreFOSPresolver;

    /* Copies the problem and the options; nothing the caller passes is retained.
     * NULL options select the interior-point preset.
     *
     * prefos_create and prefos_presolve run on threads of their own when the
     * problem has nnz(A) + nnz(Q) + nnz(G), or columns and rows, of
     * `parallel_min_nonzeros` (2e6) or more: `threads` of them (0, the default:
     * the Super and Performance cores on macOS, the CPUs of the process's
     * affinity on Linux, the online cores elsewhere, at most 8; 1: none). The
     * threads live only during the call, and every result is the same, bit for
     * bit, whatever their number. A presolver is used by one thread at a time. */
    PREFOS_API PreFOSStatus prefos_create(const PreFOSProblem *problem,
                                          const PreFOSOptions *options,
                                          PreFOSPresolver **presolver);

    PREFOS_API PreFOSStatus prefos_presolve(PreFOSPresolver *presolver);

    /* The reduced problem, owned by the presolver; NULL before prefos_presolve
     * succeeds. */
    PREFOS_API const PreFOSProblem *prefos_reduced(const PreFOSPresolver *presolver);

    /* Frees the reduced problem after the caller has copied it; recovery stays
     * available. What recovery may read of it (the free columns' system, design
     * §10) is kept first; without memory for that, the reduced problem stays, as if
     * not released (prefos_reduced still returns it), until prefos_presolve or
     * prefos_free. */
    PREFOS_API void prefos_release_reduced(PreFOSPresolver *presolver);

    /* Where the reduced problem comes from: columns[k] is the input column of
     * reduced column k, rows[r] the input row of reduced row r or -1 for a row the
     * presolve generated, among them the rows of G that became rows of A (affine
     * coordinates of orthants, and those faces and splits leave). Valid until the
     * next prefos_presolve or prefos_free, also after prefos_release_reduced. */
    PREFOS_API PreFOSStatus prefos_reduced_indices(const PreFOSPresolver *presolver,
                                                   const int32_t **columns,
                                                   const int32_t **rows);

    /* affine_rows[r] is the input row of G of reduced row r of G; rows of G keep
     * their input index through the presolve, so that this map, like the others,
     * places a reduced point in the input's numbering. Valid as
     * prefos_reduced_indices; affine_rows may be NULL when the reduced problem has
     * no rows of G. */
    PREFOS_API PreFOSStatus prefos_reduced_affine_indices(
        const PreFOSPresolver *presolver, const int32_t **affine_rows);

    /* A proper face of a cone of the input problem to which the presolve reduced it
     * (design §7, restrict_cone): the points of the cone whose `zero` slots vanish,
     * F = K ∩ {x_zero = 0}. The rows that expose it force every feasible point onto
     * it, so normals to F serve as well as normals to K, and its dual F* =
     * cl(K* + span e_zero), larger than K*, holds the normals PREFOS_PRIMAL_DUAL and
     * PREFOS_FARKAS recover with face_normals. Several faces of one cone (later
     * faces of the face, faces of the blocks of a split) are listed as one, the
     * union of their zero slots. */
    typedef struct
    {
        int32_t affine; /* nonzero: affine[cone]; zero: cones[cone] */
        int32_t cone;   /* the cone's index in the input problem */
        int32_t n_zero; /* number of zero slots */
        const int32_t
            *zero; /* the zero slots, increasing, each below the cone's dim */
    } PreFOSFace;

    /* The proper faces of the last presolve, at most one per input cone, in the
     * order of the input's direct cones, then its affine cones. Valid as
     * prefos_reduced_indices; *faces may be NULL when *count is 0. */
    PREFOS_API PreFOSStatus prefos_faces(const PreFOSPresolver *presolver,
                                         int32_t *count, const PreFOSFace **faces);

    PREFOS_API void prefos_free(PreFOSPresolver *presolver);

    /* ---- Recovery
     * ----------------------------------------------------------------------- */

    typedef enum
    {
        PREFOS_PRIMAL = 0,  /* x */
        PREFOS_PRIMAL_DUAL, /* x, y, z, affine_z */
        PREFOS_FARKAS,      /* infeasibility certificate y, z, affine_z: A'y + z +
                               G'affine_z = 0 */
        PREFOS_RAY          /* recession direction x: unboundedness certificate */
    } PreFOSRecovery;

    /* What the correction of free stationarity did (PreFOSRequest.free_stationarity,
     * design §10). F is the set of the reduced problem's free columns: both bounds
     * infinite, in no direct cone and in no row of G, so that their normal z is 0.
     */
    typedef struct
    {
        int32_t columns;    /* |F| */
        int32_t rows;       /* rows of A with an entry in F where y moves: equality
                               rows and inequality rows active at x within the
                               tolerance */
        int32_t iterations; /* of the least-squares solve (CGLS) */
        int32_t applied;    /* nonzero: the reduced point was corrected */
        int32_t refused;    /* nonzero: the change would move another normal by more
                               than the tolerance, and was not applied */
        /* max over F of |grad f_j + (A'y)_j| on the reduced problem, before and
         * after the change (after: rounding, or the part a rank-deficient A_F cannot
         * reach) */
        double residual, residual_after;
        double step; /* the change of y, infinity norm */
        /* the largest move of another normal, relative to its scale: |dz_j| /
         * max(1, |z_j|) for a column, ||dz_K||_2 / max(1, max |z_K|) for a cone; the
         * change is refused when it exceeds the request's tolerance */
        double move;
        double seconds; /* the correction's, the build of its system included */
    } PreFOSFreeReport;

    typedef struct
    {
        PreFOSRecovery kind;
        /* Nonzero: accept, where the presolve reduced a cone to a proper face,
         * normals to that face (PreFOSFace) in place of standard multipliers, for
         * PRIMAL_DUAL and FARKAS. They pass prefos_evaluate_faces with the list of
         * prefos_faces, not prefos_evaluate. */
        int face_normals;
        /* feasibility tolerance of the reduced point: the scale at which an inverse
         * judges what the reduced point leaves, such as whether the repair of a
         * multiplier after a face exists (design §10), and at which PRIMAL_DUAL
         * returns a column's z as given, its stationarity residual within the
         * tolerance at the scale of its terms, rather than derived from
         * stationarity (design §7) */
        double tolerance;
        /* Nonzero, for PRIMAL_DUAL: before the replay, change the reduced y on the
         * equality rows, and the inequality rows x meets within `tolerance`, by the
         * least-norm amount that makes the stationarity of the reduced problem's
         * free columns exact, grad f_j + (A'y)_j = 0, and move the other normals of
         * those rows' columns with it (design §10). Refused, and the point recovered
         * as it is, when another normal, or the y of an inequality row, would move
         * by more than `tolerance` at its scale. Ignored by the other kinds; 0
         * leaves recovery as it was. */
        int free_stationarity;
        /* Optional: written with what that correction did whenever
         * free_stationarity is set (zero for the other kinds). */
        PreFOSFreeReport *free_report;
    } PreFOSRequest;

    /* A point of a problem in its own dimensions: x and z have n entries, y one per
     * row of A, affine_z one per row of G. Vectors a request does not use may be
     * NULL. */
    typedef struct
    {
        double *x, *y, *z, *affine_z;
    } PreFOSPoint;

    /* The same, read-only. */
    typedef struct
    {
        const double *x, *y, *z, *affine_z;
    } PreFOSPointView;

    /* Maps a point of the reduced problem to the input problem.
     *
     *   PRIMAL       reduced x                    ->  x
     *   PRIMAL_DUAL  reduced x, y, z, affine_z    ->  x, y, z, affine_z
     *   FARKAS       reduced y, z, affine_z       ->  y, z, affine_z
     *   RAY          reduced x                    ->  x
     *
     * FARKAS takes a certificate that the reduced problem is infeasible, (y, z,
     * affine_z) with A'y + z + G'affine_z = 0, y and z normal to the sides and
     * bounds they point to, -z on a direct cone and -affine_z in the dual cones,
     * and a negative support value, and returns one of the input problem with the
     * same support value (prefos_evaluate, PREFOS_FARKAS). RAY takes a recession
     * direction of the reduced problem with H x = 0 and c'x < 0 and returns one of
     * the input problem with the same slope.
     *
     * The reduced z carries the normals of bounds the presolve introduced; the
     * returned z is recomputed from stationarity, z = -(grad f(x) + A'y +
     * G'affine_z), without the gradient for FARKAS, so that its part on a direct
     * cone is the cone's multiplier. affine_z is read only when the reduced problem
     * has rows of G, and written when the input has: the presolve moves rows of G to
     * A, removes and regroups them, and recovery gives each its multiplier back.
     *
     * A free column's normal is zero, so the residual of its stationarity at the
     * reduced point becomes a dual infeasibility of the input. With
     * free_stationarity, PRIMAL_DUAL removes it on the reduced problem first (see
     * PreFOSRequest); the reduced point itself is not modified.
     *
     * Returns PREFOS_UNAVAILABLE when a reduction does not support the request (a
     * proper face, for standard multipliers, supports them only through a repair),
     * PREFOS_NUMERICAL when a repair finds no standard multiplier at the request's
     * tolerance: the reduced point's multiplier of a face lies too far from the
     * cone's dual to be moved into it (design §10; face_normals returns the face's
     * normal instead), and PREFOS_INVALID for a missing vector. Original vectors are
     * written only on PREFOS_OK. */
    PREFOS_API PreFOSStatus prefos_recover(const PreFOSPresolver *presolver,
                                           const PreFOSRequest *request,
                                           const PreFOSPointView *reduced,
                                           PreFOSPoint *original);

    /* ---- Evaluation
     * --------------------------------------------------------------------- */

    /* Optimality and certificate measures of a point on a problem. Every measure is
     * relative and zero for an exact solution or certificate. The fields each kind
     * fills (the others are zero):
     *   PRIMAL       primal_objective, primal_residual
     *   PRIMAL_DUAL  all but certificate_value
     *   FARKAS       dual_residual, dual_cone_residual, certificate_value
     *   RAY          primal_residual, dual_residual, certificate_value
     * Certificates are directions and are measured at unit length: (y, z, affine_z)
     * with |y| + |z| + |affine_z| = 1 for FARKAS, |x| = 1 for RAY (infinity norms).
     * Normals recovered with face_normals belong to an exposed face, so their
     * dual_cone_residual against the original cones may be positive by design;
     * prefos_evaluate_faces measures them against the faces. */
    typedef struct
    {
        double primal_objective;
        double dual_objective;
        /* |primal - dual| / (1 + |primal| + |dual|) */
        double objective_gap;
        /* rows, bounds, direct and affine cones; for RAY, recession conditions */
        double primal_residual;
        /* stationarity; FARKAS: A'y + z + G'affine_z; RAY: the Hessian times x */
        double dual_residual;
        /* y, z and affine_z outside their normal or dual cones */
        double dual_cone_residual;
        double complementarity;
        /* FARKAS: the support value, negative for a certificate of infeasibility.
         * RAY: c'x / (|c| |x|), negative for a certificate of unboundedness. */
        double certificate_value;
    } PreFOSResiduals;

    /* Returns PREFOS_INVALID for an invalid problem or a missing vector, with every
     * measure +inf; a point with nonfinite entries gives PREFOS_OK and +inf
     * measures. A problem with crossed sides or bounds is valid, and infeasible. */
    PREFOS_API PreFOSStatus prefos_evaluate(const PreFOSProblem *problem,
                                            PreFOSRecovery kind,
                                            const PreFOSPointView *point,
                                            PreFOSResiduals *residuals);

    /* prefos_evaluate for normals recovered with face_normals: the multipliers of
     * the cones that `faces` lists (prefos_faces of a presolve of this problem) are
     * measured against the duals of their faces, F* = cl(K* + span e_zero), instead
     * of K*, in dual_cone_residual. Each face must name a cone of the problem and
     * slots within it; several faces of one cone count as their union. With no
     * faces it is prefos_evaluate. */
    PREFOS_API PreFOSStatus prefos_evaluate_faces(const PreFOSProblem *problem,
                                                  PreFOSRecovery kind,
                                                  const PreFOSPointView *point,
                                                  int32_t n_faces,
                                                  const PreFOSFace *faces,
                                                  PreFOSResiduals *residuals);

    /* ---- Statistics
     * --------------------------------------------------------------------- */

    /* A statistic of the last presolve, by key (design §13); PREFOS_INVALID for an
     * unknown key.
     *
     * The problem, input and reduced (prefix "reduced_"):
     *   "rows", "columns"
     *   "nonzeros"            of A
     *   "quadratic_nonzeros"  of Q, upper triangle
     *   "affine_nonzeros"     of G
     *   "cones", "cone_dimension"           direct cones other than orthants, which
     *                                       are bounds, and the sum of their dims
     *   "affine_cones", "affine_dimension"  affine cones and their rows of G (the
     *                                       reduced problem has no affine orthants:
     *                                       they are rows of A)
     *   "psd_order", "psd_max_order"        PSD orders, direct and affine: sum and
     *                                       largest
     * The run:
     *   "seconds", "rounds"   the presolve's time and level rounds
     *   "records"             the reductions on the tape, which recovery replays
     *   "faces"               input cones reduced to a proper face (prefos_faces)
     *   "support_tests"       cone slices tested for support (design §6.8)
     * Per rule, by its name ("propagation", "elimination", ...):
     *   "<rule>.calls", "<rule>.plans", "<rule>.steps" (steps committed),
     *   "<rule>.rejected" (steps its primitives refused), "<rule>.nonzeros"
     *   (nonzeros of A and G its commits removed, net), "<rule>.seconds"
     * Per primitive, by its name ("fix", "bound", "side", "drop_row", "substitute",
     * "merge", "fix_at_infinity", "project", "restrict_cone", ...):
     *   "<primitive>.records" (its records on the tape) */
    PREFOS_API PreFOSStatus prefos_stat(const PreFOSPresolver *presolver,
                                        const char *key, double *value);

    PREFOS_API const char *prefos_status_string(PreFOSStatus status);

#ifdef __cplusplus
}
#endif

#endif
