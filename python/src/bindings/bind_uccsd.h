#pragma once
#include "atomiverse/cpu/scf/ccsd.h"
#include "bind_amplitude_iteration.h"
#include "reference_run.h"

template <class Solver, class Reference, void (*Check)() = nullptr>
void bind_uccsd(nb::module_& m, const char* name)
{
    using Uccsd = ReferenceRun<Solver, Reference, Check>;
    nb::class_<Uccsd> cls(m, name, "Canonical all-electron UCCSD on a borrowed UHF reference.");
    bind_amplitude_iteration(cls);
    cls.def(nb::init<Reference&>(), nb::arg("uhf"), nb::keep_alive<1, 2>())
        .def_prop_ro("residual_l2", [](const Uccsd& self) { return self.solver.residual_l2(); })
        .def_prop_ro("residual_max", [](const Uccsd& self) { return self.solver.residual_max(); })
        .def("calc_energy", &Uccsd::template run<>, nb::arg("frame"),
             "Run fresh UHF and UCCSD. Return energies in Hartree and publish "
             "the total in Frame units.");
    if constexpr (requires(Solver& solver, ATV::cpu::Frame& frame) { solver.eom_ip_ccsd(frame, 1); })
    {
        cls.def(
            "eom_ip_ccsd",
            [](Uccsd& self, const nb::object& frame, int states) {
                return self.invoke(frame, [&](auto& work) { return self.solver.eom_ip_ccsd(work, states); });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Run UHF and UCCSD and return the lowest alpha and beta removal roots together "
            "in eV, with normalized right residuals in Hartree. Publish the parent total in Frame units.");
    }
    if constexpr (requires(Solver& solver, ATV::cpu::Frame& work) { solver.eom_ea_ccsd(work, 1); })
    {
        cls.def(
            "eom_ea_ccsd",
            [](Uccsd& self, const nb::object& frame, int states) {
                return self.invoke(frame, [&](auto& work) { return self.solver.eom_ea_ccsd(work, states); });
            },
            nb::arg("frame"), nb::arg("n_states") = 1,
            "Return the lowest signed E(N+1) - E(N) in eV over both spin channels, with right residuals in Ha. "
            "Requires molecular all-electron UHF with exact integrals. Publish the parent UCCSD energy on success.");
    }
}
