#pragma once
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/units/frame.h"
#include "path_evaluator.h"
#include "search_frame.h"
#include <nanobind/stl/string.h>

namespace ATV::python
{
inline void bind_dimer(nb::module_& m)
{
    using Dimer = cpu::path::Dimer;
    using Handle = PathHandle<Dimer>;
    nb::class_<Handle> cls(m, "Dimer", nb::type_slots(path_gc_slots<Handle>()),
                           "Search for negative curvature and stationarity on free coordinates. "
                           "atoms.fixed and fixed_axes freeze whole atoms and tagged axes. "
                           "Distances and force tolerances use Frame units.");
    bind_path_evaluators(cls);
    cls.def(nb::init<double, double, int, double, double, std::uint64_t>(), nb::arg("delta") = .01, nb::arg("dR") = .05,
            nb::arg("max_rotations") = 8, nb::arg("rot_tol") = 1e-3, nb::arg("f_tol") = .05, nb::arg("seed") = 1)
        .def(
            "set_convergence",
            [](Handle& self, double f_tol, double rot_tol) {
                self.require_idle();
                self.method.set_convergence(f_tol, rot_tol);
            },
            nb::arg("f_tol"), nb::arg("rot_tol") = 1e-3,
            "Set strict bounds on the free force norm and perpendicular endpoint force difference.")
        .def(
            "run",
            [](Handle& self, const nb::object& input, BigInt budget) {
                self.require_idle();
                auto ref = borrow_molpy_frame(input);
                auto frame = import_search_frame(*ref);
                self.method.set_units(units::frame_profile(frame));
                self.prototype = input.attr("copy")();
                BigInt count = 0;
                {
                    Handle::Running guard(self.running);
                    nb::gil_scoped_release release;
                    count = self.method.run(frame, budget);
                }
                cpu::to_molpy(frame, *ref);
                return count;
            },
            nb::arg("frame"), nb::arg("max_iter"),
            "Return iterations including the accepting midpoint. Write the last midpoint, "
            "energy and full physical forces to frame. Check converged separately.");
    const auto property = [&](const char* name, auto getter) {
        cls.def_prop_ro(name, [getter](const Handle& self) {
            self.require_idle();
            return (self.method.*getter)();
        });
    };
    property("delta", &Dimer::delta);
    property("dR", &Dimer::dR);
    property("max_rotations", &Dimer::max_rotations);
    property("rot_tol", &Dimer::rot_tol);
    property("f_tol", &Dimer::f_tol);
    property("seed", &Dimer::seed);
    property("max_force", &Dimer::max_force);
    cls.def_prop_ro("converged",
                    [](const Handle& self) {
                        self.require_idle();
                        return self.method.converged();
                    })
        .def_prop_ro("stop_reason", [](const Handle& self) {
            self.require_idle();
            return self.method.stop_reason();
        });
}
} // namespace ATV::python
