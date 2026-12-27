#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "molpy_frame_bridge.h"

namespace ATV::python {

// Harmonic endpoints only read the geometry and topology. Import once,
// return only the two requested observables.
template <class Handle>
void bind_endpoint_energies(nb::class_<Handle>& cls) {
    cls.def(
        "_endpoint_energies",
        [](Handle& a, Handle& b, nb::object obj, nb::object workspace) {
            if (cpu::task::LauncherGate{}.active())
                throw std::runtime_error(
                    "Evaluate has no MPI task payload; run locally");
            auto frame = borrow_molpy_frame(obj);
            auto first =
                cpu::from_molpy_for_run(*frame, a.driver.units().name());
            if constexpr (requires { typename Handle::EndpointWork; }) {
                auto& work =
                    nb::cast<typename Handle::EndpointWork&>(workspace);
                const auto energies = work.run(first, a.springs, b.springs);
                a.ran = b.ran = true;
                return nb::make_tuple(energies[0], energies[1]);
            } else {
                auto second = first;
                {
                    nb::gil_scoped_release release;
                    a.driver.run(first);
                    b.driver.run(second);
                }
                return nb::make_tuple(first.meta.get(kEnergy),
                                      second.meta.get(kEnergy));
            }
        },
        nb::arg("other"), nb::arg("frame"), nb::arg("workspace").none());
}

} // namespace ATV::python
