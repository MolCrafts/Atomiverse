#pragma once

#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "force_array.h"
#include "reference_run.h"
#include "result_array.h"

#include <nanobind/stl/vector.h>
#include <stdexcept>

template <class RHFHandle>
void bind_tkatchenko_scheffler(nb::module_& m)
{
    using TS = ATV::cpu::scf::TkatchenkoScheffler;
    using Handle = ReferenceRun<TS, RHFHandle>;
    using Atom = TS::Atom;
    using Correction = TS::Correction;

    nb::class_<Handle> ts(m, "TkatchenkoScheffler",
                          "Relaxed TS dispersion for isolated H, C and O molecules with vacuum STO-3G RHF.");
    nb::class_<Atom>(ts, "Atom", "Hirshfeld ratio and scaled parameters in Frame order.")
        .def_ro("volume", &Atom::volume, "Dimensionless third-moment ratio.")
        .def_ro("alpha", &Atom::alpha, "Polarizability [Bohr³].")
        .def_ro("c6", &Atom::c6, "Dispersion coefficient [Ha Bohr⁶].")
        .def_ro("radius", &Atom::radius, "Effective radius [Bohr].")
        .def_ro("adjoint", &Atom::adjoint, "Derivative of the TS energy with respect to the volume ratio [Ha].");
    nb::class_<Correction>(ts, "Correction", "Dispersion contribution without the bare RHF terms.")
        .def_ro("grid_points", &Correction::grid_points, "Quadrature size before screening.")
        .def_ro("atoms", &Correction::atoms, "Atomic diagnostics in Frame order.")
        .def_prop_ro(
            "energy", [](const Correction& c) { return c.total.energy; }, "TS energy [eV].")
        .def_prop_ro(
            "forces",
            [](const Correction& c) {
                const auto& f = c.total.forces;
                return to_force_array({f.data(), f.size()});
            },
            nb::rv_policy::move, "Relaxed TS forces [eV/Å].")
        .def_prop_ro(
            "fixed_forces",
            [](const Correction& c) {
                const auto& f = c.fixed_forces;
                return to_matrix_array({f.data(), f.size()}, f.shape(0), f.shape(1));
            },
            nb::rv_policy::move, "TS forces at fixed volume ratios [Ha/Bohr].");
    ts.def(nb::init<RHFHandle&, double, double>(), nb::arg("rhf"), nb::arg("sr"), nb::arg("damping"),
           nb::keep_alive<1, 2>(), "Retain the RHF reference for subsequent volume and force calculations.")
        .def_prop_ro(
            "sr", [](const Handle& self) { return self.solver.sr(); }, "Dimensionless radius scale.")
        .def_prop_ro(
            "damping", [](const Handle& self) { return self.solver.damping(); }, "Dimensionless Fermi steepness.")
        .def(
            "calc_volumes",
            [](Handle& self, const nb::object& frame) {
                return to_vector_array(self.invoke(frame, [&](auto& work) { return self.solver.calc_volumes(work); }));
            },
            nb::arg("frame"), nb::rv_policy::move,
            "Solve vacuum STO-3G RHF for unboxed H/C/O and return dimensionless Hirshfeld volume ratios "
            "in Frame order. Writes the bare RHF energy in Frame units and leaves the TS force snapshot unchanged.")
        .def(
            "calc_forces",
            [](Handle& self, const nb::object& frame) {
                auto result = self.invoke(frame, [&](auto& work) { return self.solver.calc_forces(work); });
                return to_force_array({result.forces.data(), result.forces.size()});
            },
            nb::arg("frame"),
            "Solve RHF on an unboxed Frame and return total RHF + TS forces (N, 3) [eV/Å]. "
            "Write total energy and forces in Frame units.")
        .def_prop_ro(
            "correction",
            [](const Handle& self) {
                const auto& correction = self.solver.correction();
                if (correction.atoms.empty())
                    throw std::runtime_error("TS correction requires a successful calc_forces(frame)");
                return correction;
            },
            nb::rv_policy::move,
            "Independent snapshot of the TS contribution from the last successful calc_forces call.");
}
