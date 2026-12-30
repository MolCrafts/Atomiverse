#pragma once

#include <utility>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/mbd.h"
#include "force_array.h"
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

    nb::class_<Handle>(m, "MBD", "Isolated MBD@rsSCS with PBE damping defaults.")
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
        .def(
            "calc_forces",
            [](Handle& self, const nb::object& frame) {
                if (!self.reference)
                    throw std::invalid_argument("MBD forces require a neutral RHF reference");
                // As for calc_energy, serialize changes to the retained RHF and its diagnostics.
                self.reference->completed = false;
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const auto result = self.model.calc_forces(work);
                ATV::cpu::to_molpy(work, *ref);
                self.reference->mark_completed();
                return to_force_array({result.forces.data(), result.forces.size()});
            },
            nb::arg("frame"), nb::rv_policy::move,
            "Relaxed RHF + MBD forces [eV/Å]. Publish total energy and forces in Frame units. Requires neutral RHF.")
        .def_prop_ro(
            "fixed_forces",
            [](const Handle& self) {
                const auto& forces = self.model.correction().fixed_forces;
                return to_matrix_array({forces.data(), forces.size()}, forces.shape()[0], 3);
            },
            nb::rv_policy::move, "Fixed-ratio dispersion forces [Ha/Bohr] from calc_forces.")
        .def_prop_ro(
            "adjoint", [](const Handle& self) { return to_vector_array(self.model.correction().adjoint); },
            nb::rv_policy::move, "Dispersion energy derivatives with respect to volume ratios [Ha].")
        .def_prop_ro(
            "correction_forces",
            [](const Handle& self) {
                const auto& forces = self.model.correction().total.forces;
                return to_force_array({forces.data(), forces.size()});
            },
            nb::rv_policy::move, "Relaxed dispersion forces alone [eV/Å].")
        .def_prop_ro(
            "correction_energy", [](const Handle& self) { return self.model.correction().total.energy; },
            "Dispersion energy alone [eV] from calc_forces.")
        .def_prop_ro(
            "screened_alpha", [](const Handle& self) { return to_vector_array(self.model.screened_alpha()); },
            nb::rv_policy::move,
            "Copy of static screened polarizabilities [Bohr³] in Frame order from the "
            "last successfully completed call, initially empty.");
}
