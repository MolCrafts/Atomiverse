#pragma once

#include "atomiverse/core/scf/rt_td.h"
#include "reference_run.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/vector.h>
#include <new>

template <class Solver, class Reference, void (*Check)() = nullptr>
void bind_rt_td(nb::module_& m, const char* name) {
    using Method = ReferenceRun<Solver, Reference, Check>;
    nb::class_<Method>(
        m, name,
        "Fixed-nuclei RHF impulse response. Timestep and kick are in atomic "
        "units. Set frozen=True for the initial Fock operator.")
        .def(
            "__init__",
            [](Method* self, Reference& reference, double timestep,
               ATV::BigInt steps, std::array<double, 3> kick, bool frozen,
               ATV::BigInt stride) {
                new (self)
                    Method(reference, timestep, steps, kick, frozen, stride);
            },
            nb::arg("reference"), nb::arg("timestep"), nb::arg("steps"),
            nb::arg("kick"), nb::arg("frozen") = false, nb::arg("stride") = 1,
            nb::keep_alive<1, 2>())
        .def("run", &Method::template run<>, nb::arg("frame"),
             "Solve RHF and return an RTTrajectory in atomic units. "
             "Reference preparation limits the gradient to 1e-12 Hartree. "
             "The Frame retains ground-state results.");
}
