#pragma once

#include <utility>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/mbd.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

template <class RHFHandle>
void bind_mbd(nb::module_& m)
{
    using ATV::cpu::scf::MBD;
    struct Handle
    {
        RHFHandle* reference = nullptr;
        MBD model;

        Handle(double beta, double damping) : model(beta, damping) {}
        Handle(RHFHandle& hf, double beta, double damping) : reference(&hf), model(hf.method, beta, damping) {}
    };

    nb::class_<Handle>(m, "MBD", "Isolated energy-only MBD@rsSCS with PBE damping defaults.")
        .def(nb::init<double, double>(), nb::arg("beta") = 0.83, nb::arg("damping") = 6.0,
             "Use the fixed Hirshfeld ratios on the Frame.")
        .def(nb::init<RHFHandle&, double, double>(), nb::arg("reference"), nb::arg("beta") = 0.83,
             nb::arg("damping") = 6.0, nb::keep_alive<1, 2>(),
             "Retain vacuum STO-3G RHF and integrate its H/C/O density on each call, ignoring any ratio column.")
        .def_prop_ro(
            "beta", [](const Handle& self) { return self.model.beta(); }, "Dimensionless range scale.")
        .def_prop_ro(
            "damping", [](const Handle& self) { return self.model.damping(); }, "Dimensionless Fermi steepness.")
        .def(
            "calc_energy",
            [](Handle& self, const nb::object& frame) {
                if (self.reference)
                    self.reference->completed = false;
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                // A retained reference mutates its determinant. Serialize these calls under the GIL.
                if (self.reference)
                {
                    const double energy = self.model.calc_energy(work);
                    self.reference->mark_completed();
                    return energy;
                }
                MBD result(self.model.beta(), self.model.damping());
                double energy = 0.0;
                {
                    nb::gil_scoped_release release;
                    energy = result.calc_energy(work);
                }
                // Publish the complete snapshot while readers hold the same GIL.
                self.model = std::move(result);
                return energy;
            },
            nb::arg("frame"),
            "Dispersion only [Ha]. Supply an unboxed Frame with atomic numbers, positions [Å] "
            "and, without an RHF reference, positive float64 atoms.hirshfeld_ratio. Leaves the Frame unchanged.")
        .def_prop_ro(
            "screened_alpha", [](const Handle& self) { return to_vector_array(self.model.screened_alpha()); },
            nb::rv_policy::move,
            "Copy of static screened polarizabilities [Bohr³] in Frame order from the "
            "last successfully completed call, initially empty.");
}
