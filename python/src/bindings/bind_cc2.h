#pragma once
#include "reference_run.h"

template <class Solver, class Reference, void (*Check)() = nullptr>
void bind_cc2(nb::module_& m, const char* name) {
    using CC2 = ReferenceRun<Solver, Reference, Check>;
    nb::class_<CC2>(m, name,
                    "Closed-shell RHF CC2 energy without gradients. Set "
                    "diis=False for Jacobi updates. "
                    "tol bounds the largest absolute amplitude change.")
        .def(nb::init<Reference&, bool, double, int>(), nb::arg("rhf"),
             nb::arg("diis") = true, nb::arg("tol") = 1e-10,
             nb::arg("max_iter") = 100, nb::keep_alive<1, 2>())
        .def_prop_ro("diis", [](const CC2& self) { return self.solver.diis; })
        .def_prop_ro("tol", [](const CC2& self) { return self.solver.tol; })
        .def_prop_ro("max_iter",
                     [](const CC2& self) { return self.solver.max_iter; })
        .def("converged",
             [](const CC2& self) { return self.solver.converged(); })
        .def("run", &CC2::template run<>, nb::arg("frame"),
             "Run fresh RHF and CC2. Return CC2Result in Hartree and write "
             "the total to frame.meta['energy'] in Frame units. Raises "
             "ValueError if amplitudes fail to converge.");
}
