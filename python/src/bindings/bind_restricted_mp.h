/// @brief Shared Python bindings for restricted MP methods.
#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <cmath>
#include <new>
#include <stdexcept>

template <class Method, class Reference, void (*Check)() = nullptr,
          bool SpinScaling = false>
void bind_restricted_mp(nb::module_& m, const char* name,
                        const char* description) {
    nb::class_<Method> method(m, name, description);
    static constexpr auto init = [](Method* self, Reference& rhf, int frozen) {
        if (frozen < 0)
            throw std::invalid_argument("frozen must be nonnegative");
        new (self) Method(rhf.method);
        self->frozen = frozen;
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
                    self->os_scale = os_scale;
                    self->ss_scale = ss_scale;
                },
                nb::arg("rhf"), nb::arg("frozen") = 0, nb::kw_only(),
                nb::arg("os_scale") = 1.0, nb::arg("ss_scale") = 1.0,
                nb::keep_alive<1, 2>())
            .def_ro("os_scale", &Method::os_scale, "Opposite-spin coefficient.")
            .def_ro("ss_scale", &Method::ss_scale, "Same-spin coefficient.");
    } else {
        method.def("__init__", init, nb::arg("rhf"), nb::arg("frozen") = 0,
                   nb::keep_alive<1, 2>());
    }
    method.def_ro("frozen", &Method::frozen)
        .def(
            "run",
            [](Method& self, nb::object frame_obj) {
                if constexpr (Check != nullptr)
                    Check();
                auto fref = borrow_molpy_frame(frame_obj);
                auto work = ATV::cpu::from_molpy(*fref);
                const auto result = [&] {
                    nb::gil_scoped_release release;
                    return self.run(work);
                }();
                ATV::cpu::to_molpy(work, *fref);
                return result;
            },
            nb::arg("frame"),
            "Run fresh RHF and correlation. Result and RHF energies are in "
            "Hartree. frame.meta['energy'] holds the correlated total in "
            "Frame units (eV for electronic, kcal/mol for real).");
}
