#pragma once
#include "atomiverse/cpu/minimize/internal/search_frame.h"
#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/units/frame.h"
#include "path_evaluator.h"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <utility>

namespace ATV::python
{
struct PythonFollowing : PathHandle<cpu::path::EigenvectorFollowing>
{
    using PathHandle::PathHandle;

    const cpu::path::EigenvectorFollowing& idle() const
    {
        require_idle();
        return method;
    }

    BigInt search(const nb::object& input, BigInt budget, cpu::path::SaddleConverged* criterion = nullptr,
                  std::string_view units = {})
    {
        require_idle();
        auto ref = borrow_molpy_frame(input);
        auto frame = cpu::minimizer::internal::import_search_frame(*ref);
        if (units.empty())
            units = units::frame_profile(frame);
        if (units::has_frame_units(frame) && units::frame_profile(frame) != units)
            throw std::invalid_argument("Match Minimize units to the Frame for EigenvectorFollowing");
        method.set_units(units);
        prototype = input.attr("copy")();
        BigInt moves = 0;
        {
            Running guard(running);
            nb::gil_scoped_release release;
            moves = criterion ? method.run(frame, budget, *criterion) : method.run(frame, budget);
        }
        cpu::to_molpy(frame, *ref);
        return moves;
    }
};
inline void bind_eigenvector_following(nb::module_& m)
{
    using E = PythonFollowing;
    nb::class_<E> cls(m, "EigenvectorFollowing", nb::type_slots(path_gc_slots<E>()),
                      "Cartesian index-one saddle search. Distances, force "
                      "tolerance and curvature threshold use the Frame units.");
    bind_path_evaluators(cls);
    cls.def(nb::init<double, double, double, double, double, int>(), nb::arg("displacement") = .001,
            nb::arg("radius") = .1, nb::arg("max_radius") = .5, nb::arg("gradient_tol") = 1e-8,
            nb::arg("curvature_tol") = 1e-8, nb::arg("initial_mode") = 0)
        .def(
            "run", [](E& self, const nb::object& frame, BigInt budget) { return self.search(frame, budget); },
            nb::arg("frame"), nb::arg("max_iter"),
            "Return accepted moves. Check converged for index-one "
            "certification.")
        .def_prop_ro("converged", [](const E& self) { return self.idle().converged(); })
        .def_prop_ro("iterations", [](const E& self) { return self.idle().iterations(); })
        .def_prop_ro("rejections", [](const E& self) { return self.idle().rejections(); })
        .def_prop_ro("spectrum", [](const E& self) { return self.idle().spectrum(); })
        .def_prop_ro("mode", [](const E& self) { return self.idle().mode(); })
        .def_prop_ro("gradient_norm", [](const E& self) { return self.idle().gradient_norm(); })
        .def_prop_ro("curvature", [](const E& self) { return self.idle().curvature(); });
    nb::class_<cpu::path::SaddleConverged>(m, "SaddleConverged", nb::dynamic_attr(),
                                           "Require stationarity and a single negative curvature on the followed "
                                           "mode.")
        .def(
            "__init__",
            [](nb::pointer_and_handle<cpu::path::SaddleConverged> self, E& search) {
                // A force function may close over its driver. Expose the
                // borrowed search to Python's cycle collector.
                self.h.attr("_search") = nb::cast(&search, nb::rv_policy::reference);
                new (self.p) cpu::path::SaddleConverged(search.method);
            },
            nb::arg("search"));
}
} // namespace ATV::python
