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
}
