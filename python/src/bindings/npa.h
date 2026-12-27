#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

template <template <class> class Property, class Handle, class... Bases>
void bind_npa(nb::class_<Handle, Bases...>& cls) {
    cls.def(
        "npa",
        [](Handle& self, nb::object frame) {
            if constexpr (requires { Handle::require_local(); })
                Handle::require_local();
            if constexpr (requires { self.completed; })
                self.completed = false;
            auto ref = borrow_molpy_frame(frame);
            auto work = ATV::cpu::from_molpy(*ref);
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
        "of population and spin. CUDA UHF releases the response reference.");
}
