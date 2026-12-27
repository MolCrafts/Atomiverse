/// @brief Common Frame entry points for native DFTB methods.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "force_array.h"
#include "molpy_frame_bridge.h"

#include <nanobind/stl/vector.h>
#include <vector>

namespace ATV::python {
/// @brief Evaluate energy and charges over a borrowed molpy.Frame.
///
/// Calls the method's Frame entry and publishes through the existing molpy
/// bridge. Existing force columns are preserved by run().
///
/// @param dftb  Borrowed method; its `last_*()` accessors are populated.
/// @param frame_obj A `molpy.Frame`.
/// @throws std::runtime_error (Python `RuntimeError`) when the SCC does not
///         converge within `max_scc`, when the frame carries an element
///         outside H/C/N/O, or on any of the boundary/k-mesh conflicts the
///         method rejects.
template <class Method>
void dftb_run(Method& dftb, nb::object frame_obj) {
    if (cpu::task::LauncherGate{}.active())
        throw std::runtime_error("DFTB has no MPI single-point task payload; "
                                 "run without the launcher");
    auto fref = borrow_molpy_frame(frame_obj);
    cpu::Frame work = cpu::from_molpy(*fref);
    {
        nb::gil_scoped_release release;
        dftb.run(work);
    }
    cpu::to_molpy(work, *fref);
}

/// @brief Solve and also return the forces as an (n_atoms, 3) array in Frame units.
template <class Method>
ForceArray dftb_forces(Method& dftb, nb::object frame_obj) {
    if (cpu::task::LauncherGate{}.active())
        throw std::runtime_error("DFTB has no MPI single-point task payload; "
                                 "run without the launcher");
    auto fref = borrow_molpy_frame(frame_obj);
    cpu::Frame work = cpu::from_molpy(*fref);
    {
        nb::gil_scoped_release release;
        dftb.forces(work);
    }
    const int n = work.nlocal();
    std::vector<double> flat(static_cast<std::size_t>(3 * n));
    for (int i = 0; i < n; ++i) {
        flat[static_cast<std::size_t>(3 * i + 0)] = work.span(kAtom_fx)[i];
        flat[static_cast<std::size_t>(3 * i + 1)] = work.span(kAtom_fy)[i];
        flat[static_cast<std::size_t>(3 * i + 2)] = work.span(kAtom_fz)[i];
    }
    cpu::to_molpy(work, *fref);
    return to_force_array(flat);
}

template <class Method, class Base>
void bind_dftb0(nb::module_& m, const char* name, const char* device) {
    nb::class_<Method, Base>(m, name,
                             "Non-SCC mio-1-1 tight binding for "
                             "neutral closed-shell CHNO molecules.")
        .def(nb::init<>())
        .def_prop_ro("device", [device](const Method&) { return device; })
        .def("run", &dftb_run<Method>, nb::arg("frame"),
             "Publish energy in Frame units and charges in e. Preserve forces.")
        .def("forces", &dftb_forces<Method>, nb::arg("frame"),
             "Publish energy, charges and forces. Return an owned (N, 3) array "
             "in Frame units.")
        .def("last_energy", &Method::last_energy,
             "Return the last total energy in eV.")
        .def(
            "last_charges",
            [](const Method& self) {
                const auto q = self.last_charges();
                return std::vector<double>(q.begin(), q.end());
            },
            "Copy Mulliken charges in e in atom order.");
}
} // namespace ATV::python
