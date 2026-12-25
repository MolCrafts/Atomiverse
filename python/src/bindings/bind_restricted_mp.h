/// @brief Shared Python bindings for restricted MP methods.
#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <new>
#include <stdexcept>

template <class Method, class Reference, void (*Check)() = nullptr>
void bind_restricted_mp(nb::module_& m, const char* name,
                        const char* description) {
    nb::class_<Method>(m, name, description)
        .def(
            "__init__",
            [](Method* self, Reference& rhf, int frozen) {
                if (frozen < 0)
                    throw std::invalid_argument("frozen must be nonnegative");
                new (self) Method(rhf.method);
                self->frozen = frozen;
            },
            nb::arg("rhf"), nb::arg("frozen") = 0, nb::keep_alive<1, 2>())
        .def_ro("frozen", &Method::frozen)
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
