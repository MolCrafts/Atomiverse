#pragma once
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/ccsd.h"
#include "molpy_frame_bridge.h"

template <class Uccsd, class Reference, void (*Check)() = nullptr>
void bind_uccsd(nb::module_& m, const char* name) {
    nb::class_<Uccsd>(
        m, name, "Canonical all-electron UCCSD on a borrowed UHF reference.")
        .def(
            "__init__",
            [](Uccsd* self, Reference& uhf, bool diis, int frozen, double tol,
               int max_iter) {
                new (self) Uccsd(uhf.method, diis, frozen, tol, max_iter);
            },
            nb::arg("uhf"), nb::arg("diis") = true, nb::arg("frozen") = 0,
            nb::arg("tol") = 1e-10, nb::arg("max_iter") = 100,
            nb::keep_alive<1, 2>())
        .def_ro("frozen", &Uccsd::frozen)
        .def_prop_ro("residual_l2", &Uccsd::residual_l2)
        .def_prop_ro("residual_max", &Uccsd::residual_max)
        .def(
            "run",
            [](Uccsd& self, nb::object frame) {
                if constexpr (Check != nullptr)
                    Check();
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                ATV::cpu::scf::CCSDResult result;
                {
                    nb::gil_scoped_release release;
                    result = self.run(work);
                }
                ATV::cpu::to_molpy(work, *ref);
                return result;
            },
            nb::arg("frame"),
            "Run fresh UHF and UCCSD. Return energies in Hartree and publish "
            "the total in Frame units.");
}
