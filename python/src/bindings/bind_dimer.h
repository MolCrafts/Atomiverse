#pragma once
#include "dimer_handle.h"
#include <cstdint>
#include <nanobind/stl/string.h>

namespace ATV::python
{
inline void bind_dimer(nb::module_& m)
{
    using cpu::path::Dimer;
    nb::class_<PythonDimer> cls(m, "Dimer", nb::type_slots(path_gc_slots<PythonDimer>()),
                                "Search for negative curvature and stationarity on free coordinates. "
                                "atoms.fixed and fixed_axes freeze whole atoms and tagged axes. "
                                "delta and dR are the half-separation and translation cap in Frame length units. "
                                "Each run starts a new mode from seed. Force tolerances use Frame units.");
    bind_path_evaluators(cls);
    cls.def(nb::init<double, double, int, double, double, std::uint64_t>(), nb::arg("delta") = .01, nb::arg("dR") = .05,
            nb::arg("max_rotations") = 8, nb::arg("rot_tol") = 1e-3, nb::arg("f_tol") = .05, nb::arg("seed") = 1)
        .def(
            "set_convergence",
            [](PythonDimer& self, double f_tol, double rot_tol) {
                self.require_idle();
                self.method.set_convergence(f_tol, rot_tol);
            },
            nb::arg("f_tol"), nb::arg("rot_tol") = 1e-3,
            "Set strict bounds on the free force norm and perpendicular endpoint force difference.")
        .def("run", &PythonDimer::run, nb::arg("frame"), nb::arg("max_iter"),
             "Return iterations including the accepting midpoint. Write the last midpoint, "
             "energy and full physical forces to frame even on exhaustion. Check converged separately.");
    const auto property = [&](const char* name, auto getter) {
        cls.def_prop_ro(name, [getter](const PythonDimer& self) { return (self.idle().*getter)(); });
    };
    property("delta", &Dimer::delta);
    property("dR", &Dimer::dR);
    property("max_rotations", &Dimer::max_rotations);
    property("rot_tol", &Dimer::rot_tol);
    property("f_tol", &Dimer::f_tol);
    property("seed", &Dimer::seed);
    cls.def_prop_ro(
           "max_force", [](const PythonDimer& s) { return s.result().max_force(); },
           "Euclidean norm of the free midpoint force in Frame force units.")
        .def_prop_ro("converged", [](const PythonDimer& s) { return s.result().converged(); })
        .def_prop_ro("stop_reason", [](const PythonDimer& s) { return s.result().stop_reason(); });
}
} // namespace ATV::python
