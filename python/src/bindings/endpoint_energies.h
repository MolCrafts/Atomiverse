#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "molpy_frame_bridge.h"

namespace ATV::python {

// Harmonic endpoints only read the geometry and topology. Import once,
// isolate the two native runs and return only the requested observables.
template <class Handle>
void bind_endpoint_energies(nb::class_<Handle>& cls) {
    cls.def("_endpoint_energies", [](Handle& a, Handle& b, nb::object obj) {
        if (cpu::task::LauncherGate{}.active())
            throw std::runtime_error(
                "Evaluate has no MPI task payload; run locally");
        auto frame = borrow_molpy_frame(obj);
        auto first = cpu::from_molpy_for_run(*frame, a.driver.units().name());
        auto second = first;
        {
            nb::gil_scoped_release release;
            a.driver.run(first);
            if constexpr (requires { a.ran; })
                a.ran = true;
            b.driver.run(second);
            if constexpr (requires { b.ran; })
                b.ran = true;
        }
        return nb::make_tuple(first.meta.get(kEnergy),
                              second.meta.get(kEnergy));
    });
}

} // namespace ATV::python
