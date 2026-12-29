#pragma once

#include "atomiverse/core/scf/rt_td.h"
#include "reference_run.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/vector.h>
#include <variant>

template <class Solver, class Reference, void (*Check)() = nullptr, class... Others>
void bind_rt_td(nb::module_& m, const char* name)
{
    using Method = std::variant<ReferenceRun<Solver, Reference, Check>, ReferenceRun<Solver, Others, Check>...>;
    nb::class_<Method> cls(m, name,
                           "Fixed-nuclei HF impulse response. Timestep and kick are in atomic "
                           "units. Set frozen=True to keep the initial Fock operators.");
    auto bind = [&]<class Handle>() {
        cls.def(
            "__init__",
            [](Method* self, Handle& reference, double dt, ATV::BigInt steps, std::array<double, 3> kick, bool frozen,
               ATV::BigInt stride) {
                new (self) Method(std::in_place_type<ReferenceRun<Solver, Handle, Check>>, reference, dt, steps, kick,
                                  frozen, stride);
            },
            nb::arg("reference"), nb::arg("timestep"), nb::arg("steps"), nb::arg("kick"), nb::arg("frozen") = false,
            nb::arg("stride") = 1, nb::keep_alive<1, 2>());
    };
    bind.template operator()<Reference>();
    (bind.template operator()<Others>(), ...);
    cls.def(
        "run",
        [](Method& self, const nb::object& frame) {
            return std::visit([&](auto& method) { return method.run(frame); }, self);
        },
        nb::arg("frame"),
        "Solve HF and return an RTTrajectory in atomic units. "
        "Reference preparation limits the gradient to 1e-12 Hartree. "
        "The Frame retains ground-state results.");
}
