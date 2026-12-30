/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Spruce: a presolver for linear, quadratic and conic optimization problems.
 *
 *   minimize    (1/2) x'Qx + (1/2) (Rx)'D(Rx) + c'x + c0
 *   subject to  row_lower <= Ax <= row_upper
 *               col_lower <=  x <= col_upper
 *               x[cone k] in K_k                (direct cones, disjoint column sets)
 *               Gx + h in K_G                    (affine cones)
 *
 * Dual convention: grad f(x) + A'y + z + G'affine_z = 0, where y is a normal to the
 * row interval at Ax, z a normal to the variable domain at x, and -affine_z lies in
 * the dual of K_G. Thus y_i <= 0 when row i is at its lower side and y_i >= 0 at its
 * upper side; the same holds for z_j and the bounds of column j; and -z restricted
 * to a direct cone lies in its dual cone. */

#ifndef SPRUCE_H
#define SPRUCE_H

#include <stdbool.h>
#include <stdint.h>

#if defined(_WIN32) && defined(SPRUCE_SHARED)
#if defined(SPRUCE_BUILDING)
#define SPRUCE_API __declspec(dllexport)
#else
#define SPRUCE_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define SPRUCE_API __attribute__((visibility("default")))
#else
#define SPRUCE_API
#endif

#define SPRUCE_VERSION_MAJOR 0
#define SPRUCE_VERSION_MINOR 1
#define SPRUCE_VERSION_PATCH 2
#define SPRUCE_VERSION                                                              \
    (10000 * SPRUCE_VERSION_MAJOR + 100 * SPRUCE_VERSION_MINOR +                    \
     SPRUCE_VERSION_PATCH)

#ifdef __cplusplus
extern "C"
{
#endif

    /* SPRUCE_VERSION of the library, to compare with the header's. */
    SPRUCE_API int spruce_version(void);

    typedef enum
    {
        SPRUCE_OK = 0,
        SPRUCE_INFEASIBLE,              /* presolve proved the problem infeasible */
        SPRUCE_UNBOUNDED_OR_INFEASIBLE, /* presolve found an improving ray */
        SPRUCE_INVALID,                 /* invalid argument or model */
        SPRUCE_NO_MEMORY,
        SPRUCE_UNAVAILABLE, /* recovery the reductions do not support */
        SPRUCE_NUMERICAL    /* recovery could not meet its tolerance */
    } SpruceStatus;

    /* ---- Problem data --------------------------------------------------- */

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
    } SpruceSparse;

    /* The cones, with their coordinates in order:
     *   NONNEGATIVE  x >= 0
     *   SOC          (t, x): ||x|| <= t
     *   RSOC         (u, v, x): ||x||^2 <= 2uv, u >= 0, v >= 0
     *   PSD          svec(X) of a positive semidefinite X: its lower triangle row
     *                by row (X_00, X_10, X_11, X_20, ...), off-diagonal entries
     *                scaled by sqrt(2)
     *   EXP          (x, y, z): y exp(x / y) <= z, y > 0, or x <= 0, y = 0, z >= 0
     *   POW          (x, y, z): x^alpha y^(1 - alpha) >= |z|, x >= 0, y >= 0 */
    typedef enum
    {
        SPRUCE_NONNEGATIVE = 0,
        SPRUCE_SOC,
        SPRUCE_RSOC,
        SPRUCE_PSD,
        SPRUCE_EXP,
        SPRUCE_POW
    } SpruceConeType;

    typedef struct
    {
        SpruceConeType type;
        int32_t dim;   /* number of coordinates */
        int32_t order; /* PSD: matrix order, with dim = order (order + 1) / 2 */
        double alpha;  /* POW: exponent in (0, 1) */
        /* direct cones: the member columns in cone order; affine cones: NULL */
        const int32_t *index;
    } SpruceCone;

    /* Bounds are given for every column; members of a direct cone other than the
     * nonnegative orthant must have bounds (-inf, inf). A nonnegative cone is
     * equivalent to zero lower bounds (its members keep their bounds, raised to
     * zero). The number of constraints is A.rows. Q, R, D, cones, G and h are
     * optional. */
    typedef struct
    {
        int32_t n;
        SpruceSparse A;
        const double *row_lower, *row_upper; /* +-INFINITY for absent sides */
        const double *col_lower, *col_upper;
        const double *c;
        double c0;
        SpruceSparse Q;  /* n x n, symmetric, given by its upper triangle */
        SpruceSparse R;  /* k x n */
        const double *D; /* k finite weights of either sign */
        int32_t n_cones;
        const SpruceCone *cones;
        SpruceSparse G; /* rows grouped by affine cone, in the order of `affine` */
        const double *h;
        int32_t n_affine;
        const SpruceCone *affine;
    } SpruceProblem;

    /* ---- Options -------------------------------------------------------- */

    typedef enum
    {
        SPRUCE_PRESET_IPM = 0,    /* interior-point solvers */
        SPRUCE_PRESET_FIRST_ORDER /* first-order solvers */
    } SprucePreset;

    /* Options are named numbers set on top of a preset: switches take 0 or 1, and
     * counts are rounded down. The README lists the main ones;
     * src/options/options.def lists every option with its range and its value in
     * each preset. spruce_options_create returns NULL for an unknown preset or
     * without memory; spruce_options_set and spruce_options_get return
     * SPRUCE_INVALID for an unknown key, and spruce_options_set for a value outside
     * the option's range. */
    typedef struct SpruceOptions SpruceOptions;

    SPRUCE_API SpruceOptions *spruce_options_create(SprucePreset preset);
    SPRUCE_API SpruceStatus spruce_options_set(SpruceOptions *options,
                                               const char *key, double value);
    SPRUCE_API SpruceStatus spruce_options_get(const SpruceOptions *options,
                                               const char *key, double *value);
    SPRUCE_API void spruce_options_free(SpruceOptions *options);

    /* ---- Presolve ------------------------------------------------------- */

    typedef struct SprucePresolver SprucePresolver;

    /* Copies the problem and the options; nothing the caller passes is retained.
     * NULL options select the interior-point preset.
     *
     * spruce_create and spruce_presolve run on threads of their own when the
     * problem has nnz(A) + nnz(Q) + nnz(G), or columns and rows, of at least the
     * option `parallel_min_nonzeros`. The option `threads` sets their number: 0
     * chooses (the Super and Performance cores on macOS, the CPUs of the process's
     * affinity on Linux, the online cores elsewhere, at most
     * `threads_automatic_max`), 1 runs serially, as does a library built without
     * threads. The threads live only during the call, and every result is the
     * same, bit for bit, whatever their number. A presolver is used by one thread
     * at a time. */
    SPRUCE_API SpruceStatus spruce_create(const SpruceProblem *problem,
                                          const SpruceOptions *options,
                                          SprucePresolver **presolver);

    SPRUCE_API SpruceStatus spruce_presolve(SprucePresolver *presolver);

    /* The reduced problem, owned by the presolver; NULL before spruce_presolve
     * succeeds. */
    SPRUCE_API const SpruceProblem *spruce_reduced(const SprucePresolver *presolver);

    /* Frees the reduced problem once the caller has copied it; recovery stays
     * available. The part of it that free_stationarity reads (SpruceRequest) is
     * kept first; without memory for that, the reduced problem is not freed, and
     * spruce_reduced still returns it. */
    SPRUCE_API void spruce_release_reduced(SprucePresolver *presolver);

    /* Where the reduced problem comes from: columns[k] is the input column of
     * reduced column k, rows[r] the input row of reduced row r or -1 for a row the
     * presolve generated, among them the rows of G that became rows of A (affine
     * coordinates of orthants, and those faces and splits leave). Of the columns or
     * rows that folding joined into one, it is the one that stayed. Valid until the
     * next spruce_presolve or spruce_free, also after spruce_release_reduced. */
    SPRUCE_API SpruceStatus spruce_reduced_indices(const SprucePresolver *presolver,
                                                   const int32_t **columns,
                                                   const int32_t **rows);

    /* affine_rows[r] is the input row of G of reduced row r of G; rows of G keep
     * their input index through the presolve, so that this map, like the others,
     * places a reduced point in the input's numbering. Valid as
     * spruce_reduced_indices; affine_rows may be NULL when the reduced problem has
     * no rows of G. */
    SPRUCE_API SpruceStatus spruce_reduced_affine_indices(
        const SprucePresolver *presolver, const int32_t **affine_rows);

    /* A proper face of a cone of the input problem to which the presolve reduced it:
     * the points of the cone whose `zero` slots vanish, F = {x in K : x_zero = 0}.
     * The rows that expose it force every feasible point onto it, so normals to F
     * serve as well as normals to K; its dual F* = cl(K* + span e_zero), larger
     * than K*, holds the normals SPRUCE_PRIMAL_DUAL and SPRUCE_FARKAS recover with
     * face_normals. Several faces of one cone (faces of the face, faces of the
     * blocks of a split) are listed as one, the union of their zero slots. */
    typedef struct
    {
        int32_t affine; /* nonzero: affine[cone]; zero: cones[cone] */
        int32_t cone;   /* the cone's index in the input problem */
        int32_t n_zero; /* number of zero slots */
        /* the zero slots, increasing, each below the cone's dim */
        const int32_t *zero;
    } SpruceFace;

    /* The proper faces of the last presolve, at most one per input cone, in the
     * order of the input's direct cones, then its affine cones. Valid as
     * spruce_reduced_indices; *faces may be NULL when *count is 0. */
    SPRUCE_API SpruceStatus spruce_faces(const SprucePresolver *presolver,
                                         int32_t *count, const SpruceFace **faces);

    SPRUCE_API void spruce_free(SprucePresolver *presolver);

    /* ---- Recovery ------------------------------------------------------- */

    typedef enum
    {
        SPRUCE_PRIMAL = 0,  /* x */
        SPRUCE_PRIMAL_DUAL, /* x, y, z, affine_z */
        SPRUCE_FARKAS,      /* infeasibility certificate (y, z, affine_z) */
        SPRUCE_RAY          /* unboundedness certificate: a recession direction x */
    } SpruceRecovery;

    /* What the correction of SpruceRequest.free_stationarity did. F is the set of
     * the reduced problem's free columns: both bounds infinite, in no direct cone
     * and in no row of G, so that their normal z is 0. */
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
    } SpruceFreeReport;

    typedef struct
    {
        SpruceRecovery kind;
        /* Nonzero: accept, where the presolve reduced a cone to a proper face,
         * normals to that face (SpruceFace) in place of standard multipliers, for
         * PRIMAL_DUAL and FARKAS. They pass spruce_evaluate_faces with the list of
         * spruce_faces, not spruce_evaluate. */
        int face_normals;
        /* Feasibility tolerance of the reduced point: the scale at which recovery
         * judges what the reduced point leaves, such as whether a multiplier can be
         * repaired after a face (SPRUCE_NUMERICAL otherwise) and whether a column
         * keeps its replayed z (spruce_recover). */
        double tolerance;
        /* Nonzero, for PRIMAL_DUAL: before the replay, change the reduced y on the
         * equality rows, and the inequality rows x meets within `tolerance`, by the
         * least-norm amount that makes the stationarity of the reduced problem's
         * free columns exact, grad f_j + (A'y)_j = 0, and move the other normals of
         * those rows' columns with it. Refused, and the point recovered as it is,
         * when another normal, or the y of an inequality row, would move by more
         * than `tolerance` at its scale. Ignored by the other kinds. */
        int free_stationarity;
        /* Optional: written with what that correction did whenever
         * free_stationarity is set (zero for the other kinds). */
        SpruceFreeReport *free_report;
    } SpruceRequest;

    /* A point of a problem in its own dimensions: x and z have n entries, y one per
     * row of A, affine_z one per row of G. Vectors a request does not use may be
     * NULL. */
    typedef struct
    {
        double *x, *y, *z, *affine_z;
    } SprucePoint;

    /* The same, read-only. */
    typedef struct
    {
        const double *x, *y, *z, *affine_z;
    } SprucePointView;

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
     * same support value (spruce_evaluate, SPRUCE_FARKAS). RAY takes a recession
     * direction of the reduced problem with H x = 0 and c'x < 0 and returns one of
     * the input problem with the same slope.
     *
     * The reduced z carries the normals of bounds the presolve introduced; the
     * returned z is derived from stationarity, z = -(grad f(x) + A'y +
     * G'affine_z), without the gradient for FARKAS, so that its part on a direct
     * cone is the cone's multiplier. For PRIMAL_DUAL, a column whose replayed z
     * meets its stationarity within `tolerance`, at the scale of its terms, keeps
     * it. affine_z is read only when the reduced problem has rows of G, and written
     * when the input has: the presolve moves rows of G to A, removes and regroups
     * them, and recovery gives each its multiplier back.
     *
     * A free column's normal is zero, so the residual of its stationarity at the
     * reduced point becomes a dual infeasibility of the input. With
     * free_stationarity, PRIMAL_DUAL removes it on the reduced problem first (see
     * SpruceRequest); the reduced point itself is not modified.
     *
     * Returns SPRUCE_UNAVAILABLE when a reduction does not support the request (a
     * proper face, for standard multipliers, supports them only through a repair),
     * SPRUCE_NUMERICAL when a repair finds no standard multiplier at the request's
     * tolerance: the reduced point's multiplier of a face lies too far from the
     * cone's dual to be moved into it (face_normals returns the face's normal
     * instead), and SPRUCE_INVALID for a missing vector. Original vectors are
     * written only on SPRUCE_OK. */
    SPRUCE_API SpruceStatus spruce_recover(const SprucePresolver *presolver,
                                           const SpruceRequest *request,
                                           const SprucePointView *reduced,
                                           SprucePoint *original);

    /* ---- Evaluation ----------------------------------------------------- */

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
     * dual_cone_residual against the original cones may be positive;
     * spruce_evaluate_faces measures them against the faces. */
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
    } SpruceResiduals;

    /* Returns SPRUCE_INVALID for an invalid problem or a missing vector, with every
     * measure +inf; a point with nonfinite entries gives SPRUCE_OK and +inf
     * measures. A problem with crossed sides or bounds is valid, and infeasible. */
    SPRUCE_API SpruceStatus spruce_evaluate(const SpruceProblem *problem,
                                            SpruceRecovery kind,
                                            const SprucePointView *point,
                                            SpruceResiduals *residuals);

    /* spruce_evaluate for normals recovered with face_normals: the multipliers of
     * the cones that `faces` lists (spruce_faces of a presolve of this problem) are
     * measured against the duals of their faces, F* = cl(K* + span e_zero), instead
     * of K*, in dual_cone_residual. Each face must name a cone of the problem and
     * slots within it; several faces of one cone count as their union. With no
     * faces it is spruce_evaluate. */
    SPRUCE_API SpruceStatus spruce_evaluate_faces(const SpruceProblem *problem,
                                                  SpruceRecovery kind,
                                                  const SprucePointView *point,
                                                  int32_t n_faces,
                                                  const SpruceFace *faces,
                                                  SpruceResiduals *residuals);

    /* ---- Statistics ----------------------------------------------------- */

    /* A statistic of the last presolve, by key; SPRUCE_INVALID for an unknown key.
     *
     * The problem, input and reduced (prefix "reduced_"):
     *   "rows", "columns"
     *   "nonzeros"            of A
     *   "quadratic_nonzeros"  of Q, upper triangle
     *   "affine_nonzeros"     of G
     *   "cones", "cone_dimension"           direct cones other than orthants (which
     *                                       are bounds) and the sum of their dims
     *   "affine_cones", "affine_dimension"  affine cones and their rows of G; the
     *                                       reduced problem's affine orthants are
     *                                       rows of A
     *   "psd_order", "psd_max_order"        sum and largest of the PSD orders,
     *                                       direct and affine
     * The run:
     *   "seconds", "rounds"   the presolve's time and level rounds
     *   "records"             the reductions on the tape, which recovery replays
     *   "faces"               input cones reduced to a proper face (spruce_faces)
     *   "support_tests"       cone slices tested for support
     * Per rule, by its name ("propagation", "elimination", ...):
     *   "<rule>.calls", "<rule>.plans", "<rule>.steps" (steps committed),
     *   "<rule>.rejected" (steps its primitives refused), "<rule>.nonzeros"
     *   (nonzeros of A and G its commits removed, net), "<rule>.seconds"
     * Per primitive, by its name ("fix", "bound", "side", "drop_row", "substitute",
     * "merge", "fold", "fix_at_infinity", "project", "restrict_cone", ...):
     *   "<primitive>.records" (its records on the tape) */
    SPRUCE_API SpruceStatus spruce_stat(const SprucePresolver *presolver,
                                        const char *key, double *value);

    SPRUCE_API const char *spruce_status_string(SpruceStatus status);

#ifdef __cplusplus
}
#endif

#endif
