/// @brief Shared Python bindings for MP methods.
#pragma once

#include "force_array.h"
#include "reference_run.h"

template <class Solver, class Reference, void (*Check)() = nullptr>
void bind_restricted_mp(nb::module_& m, const char* name, const char* description, const char* reference = "rhf",
                        const char* spin_scaling_doc =
                            "Scale the opposite-spin and same-spin energies (finite, 1 and 1). "
                            "SCS is (1.2, 1/3), SOS is (1.3, 0).")
{
    using Method = ReferenceRun<Solver, Reference, Check>;
    nb::class_<Method> method(m, name, description);
    if constexpr (requires(Solver& solver) { solver.set_semicanonical(true); })
    {
        method
            .def(
                "calc_forces",
                [](Method& self, const nb::object& frame) {
                    const auto result = self.invoke(frame, [&](auto& work) { return self.solver.calc_forces(work); });
                    return to_force_array({result.forces.data(), result.forces.size()});
                },
                nb::arg("frame"),
                "Return unscaled diagonal ROMP2 forces in eV/Å by central differences at ±1e-4 Bohr. "
                "Write forces and total energy in Frame units.")
            .def(
                "set_semicanonical", [](Method& self, bool enabled) { self.solver.set_semicanonical(enabled); },
                nb::arg("enabled"), "Rotate occupied and virtual spin orbitals and include unscaled singles.")
            .def_prop_ro(
                "semicanonical", [](const Method& self) { return self.solver.semicanonical(); },
                "Whether to use semicanonical doubles and singles (default False).");
    }
    if constexpr (requires(Solver& solver) { solver.set_spin_scaling(1.0, 1.0); })
    {
        method
            .def(
                "set_spin_scaling",
                [](Method& self, double os_scale, double ss_scale) {
                    self.solver.set_spin_scaling(os_scale, ss_scale);
                },
                nb::arg("os_scale"), nb::arg("ss_scale"), spin_scaling_doc)
            .def_prop_ro(
                "os_scale", [](const Method& self) { return self.solver.os_scale(); }, "Opposite-spin coefficient.")
            .def_prop_ro(
                "ss_scale", [](const Method& self) { return self.solver.ss_scale(); }, "Same-spin coefficient.");
    }
    if constexpr (requires(Solver& solver, ATV::cpu::Frame& work) { solver.calc_density(work, 1); })
    {
        method.def(
            "calc_density",
            [](Method& self, const nb::object& frame, int order) {
                return self.invoke(frame, [&](auto& work) { return self.solver.calc_density(work, order); });
            },
            nb::arg("frame"), nb::arg("order") = 1,
            "Run molecular all-electron HF and canonical MP2. Return energies and unrelaxed AO densities. "
            "Order 2 includes dense (pq|rs) pair blocks, 8 n_AO^4 bytes each. No RI, MOM or spin scaling.");
    }
    method.def(nb::init<Reference&>(), nb::arg(reference), nb::keep_alive<1, 2>())
        .def(
            "set_frozen", [](Method& self, int frozen) { self.solver.set_frozen(frozen); }, nb::arg("frozen"),
            "Exclude the lowest occupied orbitals from the correlation (>= 0, 0). Open shells need 0.")
        .def_prop_ro("frozen", [](const Method& self) { return self.solver.frozen(); })
        .def("calc_energy", &Method::template run<>, nb::arg("frame"),
             "Run fresh HF and correlation. Result and HF energies are in "
             "Hartree. frame.meta['energy'] holds the correlated total in "
             "Frame units (eV for electronic, kcal/mol for real).");
}
