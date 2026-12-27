#pragma once
#include "reference_run.h"

template <class Solver, class Reference, void (*Check)() = nullptr>
auto bind_rccsd(nb::module_& m, const char* name) {
    using RestrictedCCSD = ReferenceRun<Solver, Reference, Check>;
    nb::class_<RestrictedCCSD> cls(
        m, name,
        "All-electron closed-shell CCSD. Disable DIIS for Jacobi updates.");
    cls.def(
           "__init__",
           [](RestrictedCCSD* self, Reference& rhf, bool diis, double tol,
              int max_iter) {
               new (self) RestrictedCCSD(rhf, diis, 0, tol, max_iter);
           },
           nb::arg("rhf"), nb::arg("diis") = true, nb::arg("tol") = 1e-10,
           nb::arg("max_iter") = 100, nb::keep_alive<1, 2>())
        .def_prop_ro(
            "diis", [](const RestrictedCCSD& self) { return self.solver.diis; })
        .def_prop_ro("tol",
                     [](const RestrictedCCSD& self) { return self.solver.tol; })
        .def_prop_ro(
            "max_iter",
            [](const RestrictedCCSD& self) { return self.solver.max_iter; })
        .def("converged",
             [](const RestrictedCCSD& self) { return self.solver.converged(); })
        .def("run", &RestrictedCCSD::template run<>, nb::arg("frame"),
             "Run fresh RHF and CCSD. Return CCSDResult in Hartree and publish "
             "the total in Frame units.");
    return cls;
}
