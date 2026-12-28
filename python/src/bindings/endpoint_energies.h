#pragma once

#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "molpy_frame_bridge.h"
#include <optional>

namespace ATV::python
{

// The iterator checks unit identity and complete topology before every call.
// Keep the imported topology private to this iterator. Neither endpoint
// reads special-neighbor shells or writes forces.
template <class EndpointWork, class Handle>
void bind_endpoint_energies(nb::module_& m, nb::class_<Handle>& cls, const char* name)
{
    struct Workspace
    {
        std::optional<cpu::Frame> frame;
        EndpointWork work;
    };
    nb::class_<Workspace>(m, name).def(nb::init<>());
    cls.def(
        "_endpoint_energies",
        [](Handle& a, Handle& b, nb::handle obj, Workspace& workspace) {
            if (cpu::task::LauncherGate{}.active())
                throw std::runtime_error("Evaluate has no MPI task payload; run locally");
            auto source = borrow_molpy_frame(obj);
            auto& frame = workspace.frame;
            auto& work = workspace.work;
            const auto energies = [&] {
                if (!frame)
                {
                    frame.emplace(cpu::internal::materialize(*source, cpu::internal::EmptyHost::reject, {},
                                                             std::nullopt, {}, cpu::internal::FixedAtoms::reject,
                                                             cpu::internal::SpecialList::omit));
                }
                else if constexpr (requires { work.staging(); })
                {
                    auto positions = work.staging();
                    cpu::internal::refresh_geometry(*source, *frame, positions);
                    return work.run(*frame, a.springs, b.springs, positions);
                }
                else
                {
                    cpu::internal::refresh_geometry(*source, *frame);
                }
                return work.run(*frame, a.springs, b.springs);
            }();
            if constexpr (requires { a.ran; })
                a.ran = b.ran = true;
            return nb::make_tuple(energies[0], energies[1]);
        },
        nb::arg("other"), nb::arg("frame"), nb::arg("workspace"));
}

} // namespace ATV::python
