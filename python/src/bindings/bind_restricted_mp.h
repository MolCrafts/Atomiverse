/// @brief Shared Python bindings for MP methods.
#pragma once

#include "reference_run.h"

#include <cmath>
#include <new>
#include <stdexcept>

template <class Solver, class Reference, void (*Check)() = nullptr,
          bool SpinScaling = false>
void bind_restricted_mp(nb::module_& m, const char* name,
                        const char* description,
                        const char* reference = "rhf") {
    using Method = ReferenceRun<Solver, Reference, Check>;
    nb::class_<Method> method(m, name, description);
    static constexpr auto init = [](Method* self, Reference& rhf, int frozen) {
        if (frozen < 0)
            throw std::invalid_argument("frozen must be nonnegative");
        new (self) Method(rhf);
        self->solver.frozen = frozen;
    };
    if constexpr (SpinScaling) {
        method
            .def(
                "__init__",
                [](Method* self, Reference& rhf, int frozen, double os_scale,
                   double ss_scale) {
                    if (!std::isfinite(os_scale) || !std::isfinite(ss_scale))
                        throw std::invalid_argument(
                            "os_scale and ss_scale must be finite");
                    init(self, rhf, frozen);
                    self->solver.os_scale = os_scale;
                    self->solver.ss_scale = ss_scale;
                },
                nb::arg(reference), nb::arg("frozen") = 0, nb::kw_only(),
                nb::arg("os_scale") = 1.0, nb::arg("ss_scale") = 1.0,
                nb::keep_alive<1, 2>())
            .def_prop_ro(
                "os_scale",
                [](const Method& self) { return self.solver.os_scale; },
                "Opposite-spin coefficient.")
            .def_prop_ro(
                "ss_scale",
                [](const Method& self) { return self.solver.ss_scale; },
                "Same-spin coefficient.");
    } else {
        method.def("__init__", init, nb::arg(reference), nb::arg("frozen") = 0,
                   nb::keep_alive<1, 2>());
    }
    method
        .def_prop_ro("frozen",
                     [](const Method& self) { return self.solver.frozen; })
        .def("calc_energy", &Method::template run<>, nb::arg("frame"),
             "Run fresh HF and correlation. Result and HF energies are in "
             "Hartree. frame.meta['energy'] holds the correlated total in "
             "Frame units (eV for electronic, kcal/mol for real).");
}
