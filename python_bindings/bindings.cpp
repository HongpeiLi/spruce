/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* The C API for the Python package. Problems are dictionaries of arrays, in the form
 * that problem.py gives them, and enumerators are their names without the prefix. */

#include <spruce/spruce.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace
{

/* The names in the order of their enumerations. */
constexpr const char *STATUSES[] = {
    "OK",          "INFEASIBLE", "UNBOUNDED_OR_INFEASIBLE", "INVALID", "NO_MEMORY",
    "UNAVAILABLE", "NUMERICAL"};
constexpr const char *CONES[] = {"NONNEGATIVE", "SOC", "RSOC", "PSD", "EXP", "POW"};
constexpr const char *PRESETS[] = {"IPM", "FIRST_ORDER"};
constexpr const char *KINDS[] = {"PRIMAL", "PRIMAL_DUAL", "FARKAS", "RAY"};

template <typename T, std::size_t N>
T choice(const std::string &name, const char *const (&names)[N], const char *what)
{
    const auto found = std::find(std::begin(names), std::end(names), name);
    if (found != std::end(names)) return static_cast<T>(found - std::begin(names));
    std::string message = std::string(what) + " is '" + name + "', not one of";
    for (const char *known : names) message += std::string(" ") + known;
    throw std::invalid_argument(message);
}

const char *name_of(SpruceStatus status)
{
    if (status == SPRUCE_NO_MEMORY) throw std::bad_alloc();
    return STATUSES[status];
}

/* ---- Problems ---- */

/* The entries of an array of type T; NULL for None. */
template <typename T> const T *data(const py::handle &array)
{
    if (array.is_none()) return nullptr;
    return static_cast<const T *>(array.cast<py::array>().data());
}

template <typename T> py::array_t<T> copied(const T *values, int64_t count)
{
    return py::array_t<T>(static_cast<py::ssize_t>(count), values);
}

/* A view of the arrays of a dictionary, which must outlive it. */
struct Problem
{
    SpruceProblem view{};
    std::vector<SpruceCone> cones, affine;
};

SpruceSparse sparse_of(const py::dict &problem, const char *name)
{
    if (problem[name].is_none()) return {};
    const py::tuple parts = problem[name];
    return {parts[0].cast<int32_t>(),
            problem["n"].cast<int32_t>(),
            static_cast<int64_t>(py::len(parts[2])),
            data<int64_t>(parts[1]),
            data<int32_t>(parts[2]),
            data<double>(parts[3])};
}

std::vector<SpruceCone> cones_of(const py::dict &problem, const char *name)
{
    const py::tuple parts = problem[name];
    const auto types = parts[0].cast<std::vector<std::string>>();
    const int32_t *dim = data<int32_t>(parts[1]), *order = data<int32_t>(parts[2]);
    const double *alpha = data<double>(parts[3]);
    const int32_t *index = data<int32_t>(parts[4]);
    std::vector<SpruceCone> cones;
    for (std::size_t k = 0; k < types.size(); ++k)
    {
        const auto type = choice<SpruceConeType>(types[k], CONES, "type of a cone");
        cones.push_back({type, dim[k], order[k], alpha[k], index});
        if (index) index += dim[k];
    }
    return cones;
}

Problem problem_of(const py::dict &problem)
{
    Problem p;
    p.cones = cones_of(problem, "cones");
    p.affine = cones_of(problem, "affine");
    p.view.n = problem["n"].cast<int32_t>();
    p.view.A = sparse_of(problem, "A");
    p.view.row_lower = data<double>(problem["row_lower"]);
    p.view.row_upper = data<double>(problem["row_upper"]);
    p.view.col_lower = data<double>(problem["col_lower"]);
    p.view.col_upper = data<double>(problem["col_upper"]);
    p.view.c = data<double>(problem["c"]);
    p.view.c0 = problem["c0"].cast<double>();
    p.view.Q = sparse_of(problem, "Q");
    p.view.R = sparse_of(problem, "R");
    p.view.D = data<double>(problem["D"]);
    p.view.n_cones = static_cast<int32_t>(p.cones.size());
    p.view.cones = p.cones.data();
    p.view.G = sparse_of(problem, "G");
    p.view.h = data<double>(problem["h"]);
    p.view.n_affine = static_cast<int32_t>(p.affine.size());
    p.view.affine = p.affine.data();
    return p;
}

py::object copied_sparse(const SpruceSparse &matrix)
{
    if (matrix.rows == 0) return py::none();
    return py::make_tuple(
        matrix.rows, copied(matrix.row_start, int64_t{matrix.rows} + 1),
        copied(matrix.col, matrix.nnz), copied(matrix.val, matrix.nnz));
}

py::tuple copied_cones(const SpruceCone *cones, int32_t count, bool direct)
{
    std::vector<std::string> type;
    std::vector<int32_t> dim, order, index;
    std::vector<double> alpha;
    for (const SpruceCone *cone = cones; cone != cones + count; ++cone)
    {
        type.push_back(CONES[cone->type]);
        dim.push_back(cone->dim);
        order.push_back(cone->order);
        alpha.push_back(cone->alpha);
        if (direct) index.insert(index.end(), cone->index, cone->index + cone->dim);
    }
    const auto size = static_cast<int64_t>(index.size());
    return py::make_tuple(type, copied(dim.data(), count),
                          copied(order.data(), count), copied(alpha.data(), count),
                          direct ? copied(index.data(), size)
                                 : py::object(py::none()));
}

py::dict copied_problem(const SpruceProblem &p)
{
    py::dict d;
    d["n"] = p.n;
    d["A"] = copied_sparse(p.A);
    d["row_lower"] = copied(p.row_lower, p.A.rows);
    d["row_upper"] = copied(p.row_upper, p.A.rows);
    d["col_lower"] = copied(p.col_lower, p.n);
    d["col_upper"] = copied(p.col_upper, p.n);
    d["c"] = copied(p.c, p.n);
    d["c0"] = p.c0;
    d["Q"] = copied_sparse(p.Q);
    d["R"] = copied_sparse(p.R);
    d["D"] = copied(p.D, p.R.rows);
    d["cones"] = copied_cones(p.cones, p.n_cones, true);
    d["G"] = copied_sparse(p.G);
    d["h"] = copied(p.h, p.G.rows);
    d["affine"] = copied_cones(p.affine, p.n_affine, false);
    return d;
}

/* ---- Points ---- */

SprucePointView view_of(const py::tuple &point)
{
    return {data<double>(point[0]), data<double>(point[1]), data<double>(point[2]),
            data<double>(point[3])};
}

/* ---- The presolver ---- */

class Presolver
{
  public:
    /* Presolves; the status INVALID also stands for an invalid problem. */
    Presolver(const py::dict &problem, const std::string &preset,
              const py::dict &values)
        : presolver(nullptr, &spruce_free)
    {
        const std::unique_ptr<SpruceOptions, decltype(&spruce_options_free)> options(
            spruce_options_create(choice<SprucePreset>(preset, PRESETS, "preset")),
            &spruce_options_free);
        if (!options) throw std::bad_alloc();
        for (const auto &item : values)
        {
            const auto key = item.first.cast<std::string>();
            double value;
            if (spruce_options_get(options.get(), key.c_str(), &value) != SPRUCE_OK)
                throw std::invalid_argument("there is no option '" + key + "'");
            if (spruce_options_set(options.get(), key.c_str(),
                                   item.second.cast<double>()) != SPRUCE_OK)
                throw std::invalid_argument(
                    "the option " + key + " cannot be " +
                    py::str(item.second).cast<std::string>());
        }
        const Problem p = problem_of(problem);
        SprucePresolver *created = nullptr;
        const py::gil_scoped_release release;
        status = spruce_create(&p.view, options.get(), &created);
        presolver.reset(created);
        if (status == SPRUCE_OK) status = spruce_presolve(created);
    }

    const char *status_name() const { return name_of(status); }

    /* The reduced problem, its maps to the input and the faces, all copied. */
    py::tuple reduced() const
    {
        const SpruceProblem *problem = spruce_reduced(presolver.get());
        const int32_t *columns, *rows, *affine_rows;
        const SpruceFace *face;
        int32_t count;
        spruce_reduced_indices(presolver.get(), &columns, &rows);
        spruce_reduced_affine_indices(presolver.get(), &affine_rows);
        spruce_faces(presolver.get(), &count, &face);
        py::list faces;
        for (int32_t k = 0; k < count; ++k)
            faces.append(py::make_tuple(face[k].affine != 0, face[k].cone,
                                        copied(face[k].zero, face[k].n_zero)));
        return py::make_tuple(copied_problem(*problem), copied(columns, problem->n),
                              copied(rows, problem->A.rows),
                              copied(affine_rows, problem->G.rows), faces);
    }

    void release_reduced()
    {
        const py::gil_scoped_release release;
        const std::lock_guard<std::mutex> lock(mutex);
        spruce_release_reduced(presolver.get());
    }

    double stat(const std::string &key) const
    {
        double value;
        if (spruce_stat(presolver.get(), key.c_str(), &value) != SPRUCE_OK)
            throw std::invalid_argument("there is no statistic '" + key + "'");
        return value;
    }

    /* Writes to the arrays of `original`. */
    py::tuple recover(const std::string &kind, double tolerance, bool face_normals,
                      bool free_stationarity, const py::tuple &reduced,
                      const py::tuple &original)
    {
        SpruceFreeReport f{};
        const SpruceRequest request = {choice<SpruceRecovery>(kind, KINDS, "kind"),
                                       face_normals, tolerance, free_stationarity,
                                       &f};
        const SprucePointView in = view_of(reduced), to = view_of(original);
        SprucePoint out = {const_cast<double *>(to.x), const_cast<double *>(to.y),
                           const_cast<double *>(to.z),
                           const_cast<double *>(to.affine_z)};
        SpruceStatus recovered;
        {
            const py::gil_scoped_release release;
            const std::lock_guard<std::mutex> lock(mutex);
            recovered = spruce_recover(presolver.get(), &request, &in, &out);
        }
        py::dict report;
        report["columns"] = f.columns;
        report["rows"] = f.rows;
        report["iterations"] = f.iterations;
        report["applied"] = f.applied != 0;
        report["refused"] = f.refused != 0;
        report["residual"] = f.residual;
        report["residual_after"] = f.residual_after;
        report["step"] = f.step;
        report["move"] = f.move;
        report["seconds"] = f.seconds;
        return py::make_tuple(name_of(recovered), report);
    }

  private:
    std::unique_ptr<SprucePresolver, decltype(&spruce_free)> presolver;
    SpruceStatus status;
    std::mutex mutex; /* a presolver is used by one thread at a time */
};

/* ---- Evaluation ---- */

py::tuple evaluate(const py::dict &problem, const std::string &kind,
                   const py::tuple &point, const py::list &listed)
{
    const Problem p = problem_of(problem);
    const auto recovery = choice<SpruceRecovery>(kind, KINDS, "kind");
    const SprucePointView view = view_of(point);
    std::vector<SpruceFace> faces;
    for (const py::handle &item : listed)
    {
        const auto face = item.cast<py::tuple>();
        faces.push_back({face[0].cast<bool>(), face[1].cast<int32_t>(),
                         static_cast<int32_t>(py::len(face[2])),
                         data<int32_t>(face[2])});
    }
    SpruceResiduals r;
    SpruceStatus status;
    {
        const py::gil_scoped_release release;
        status = spruce_evaluate_faces(&p.view, recovery, &view,
                                       static_cast<int32_t>(faces.size()),
                                       faces.data(), &r);
    }
    py::dict residuals;
    residuals["primal_objective"] = r.primal_objective;
    residuals["dual_objective"] = r.dual_objective;
    residuals["objective_gap"] = r.objective_gap;
    residuals["primal_residual"] = r.primal_residual;
    residuals["dual_residual"] = r.dual_residual;
    residuals["dual_cone_residual"] = r.dual_cone_residual;
    residuals["complementarity"] = r.complementarity;
    residuals["certificate_value"] = r.certificate_value;
    return py::make_tuple(name_of(status), residuals);
}

} // namespace

PYBIND11_MODULE(_core, module)
{
    const int version = spruce_version();
    module.attr("__version__") = std::to_string(version / 10000) + "." +
                                 std::to_string(version / 100 % 100) + "." +
                                 std::to_string(version % 100);
    py::class_<Presolver>(module, "Presolver")
        .def(py::init<const py::dict &, const std::string &, const py::dict &>())
        .def_property_readonly("status", &Presolver::status_name)
        .def("reduced", &Presolver::reduced)
        .def("release_reduced", &Presolver::release_reduced)
        .def("stat", &Presolver::stat)
        .def("recover", &Presolver::recover);
    module.def("evaluate", &evaluate);
}
