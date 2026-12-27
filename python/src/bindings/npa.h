#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/npa.h"
#include "molpy_frame_bridge.h"
#include "reference_run.h"

template <template <class> class Property, class Handle, class... Bases>
void bind_npa(nb::class_<Handle, Bases...>& cls) {
    cls.def(
        "npa",
        [](Handle& self, nb::object frame) {
            ReferenceUse guard(self);
            if constexpr (requires { Handle::require_local(); })
                Handle::require_local();
            if constexpr (requires { self.completed; })
                self.completed = false;
            auto ref = borrow_molpy_frame(frame);
            // The strict input schema excludes property outputs. On a
            // repeat call exclude only our own columns from a private copy,
            // preserving the original results if the next solve fails.
            nb::object input;
            using namespace ATV::cpu::scf;
            if (molrs::frame_has_block(*ref, "atoms")) {
                nb::object atoms = frame["atoms"];
                for (auto key : internal::npa_columns) {
                    if (!nb::cast<bool>(atoms.attr("__contains__")(key.key)))
                        continue;
                    if (!input.is_valid())
                        input = frame.attr("copy")();
                    input["atoms"].attr("__delitem__")(key.key);
                }
            }
            auto work = ATV::cpu::from_molpy(
                input.is_valid() ? *borrow_molpy_frame(input) : *ref);
            {
                nb::gil_scoped_release release;
                Property<decltype(self.method)>{self.method}.run(work);
            }
            ATV::cpu::to_molpy(work, *ref);
            if constexpr (requires { self.completed; })
                self.completed = true;
        },
        nb::arg("frame"),
        "Run molecular all-electron HF and write npa_population and npa_spin "
        "(alpha minus beta) in electrons and npa_charge in Frame charge units "
        "to frame['atoms']. Alpha and beta are half the sum and difference "
        "of population and spin. Use shells through f without ghost centers. "
        "CUDA UHF requires STO-3G with only s and p shells on every atom "
        "and releases the response reference.");
}
