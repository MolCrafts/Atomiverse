#pragma once

#include "atomiverse/core/scf/rt_td.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/vector.h>
#include <new>

template <class Method, class Reference, void (*Check)() = nullptr>
void bind_rt_td(nb::module_& m, const char* name) {
    nb::class_<Method>(
        m, name,
        "Fixed-nuclei RHF impulse response. Timestep and kick are in atomic "
        "units. Set frozen=True for the initial Fock operator.")
        .def(
            "__init__",
            [](Method* self, Reference& reference, double timestep,
               ATV::BigInt steps, std::array<double, 3> kick, bool frozen,
               ATV::BigInt stride) {
                new (self) Method(reference.method, timestep, steps, kick,
                                  frozen, stride);
            },
            nb::arg("reference"), nb::arg("timestep"), nb::arg("steps"),
            nb::arg("kick"), nb::arg("frozen") = false, nb::arg("stride") = 1,
            nb::keep_alive<1, 2>())
        .def(
            "run",
            [](Method& self, nb::object frame) {
                if constexpr (Check != nullptr)
                    Check();
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                auto trace = [&] {
                    nb::gil_scoped_release release;
                    return self.run(work);
                }();
                ATV::cpu::to_molpy(work, *ref);
                return trace;
            },
            nb::arg("frame"),
            "Solve RHF and return an RTTrajectory in atomic units. "
            "Reference preparation limits the gradient to 1e-12 Hartree. "
            "The Frame retains ground-state results.");
}
