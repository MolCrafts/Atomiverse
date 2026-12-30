#pragma once

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "force_array.h"
#include "reference_run.h"
#include "result_array.h"

#include <algorithm>
#include <nanobind/stl/vector.h>
#include <stdexcept>
#include <variant>
#include <vector>

template <class RHFHandle, class RKSHandle>
void bind_tkatchenko_scheffler(nb::module_& m)
{
    using TS = ATV::cpu::scf::TkatchenkoScheffler;
    using Atom = TS::Atom;
    using Correction = TS::Correction;

    using RhfRun = ReferenceRun<TS, RHFHandle>;
    using RksRun = ReferenceRun<TS, RKSHandle>;

    class Handle
    {
      public:
        Handle(RHFHandle& hf, double sr, double damping) : run_(std::in_place_type<RhfRun>, hf, sr, damping) {}
        Handle(RKSHandle& ks, double sr, double damping) : run_(std::in_place_type<RksRun>, ks, sr, damping) {}

        [[nodiscard]] const TS& solver() const
        {
            return std::visit([](const auto& run) -> const TS& { return run.solver; }, run_);
        }

        VectorArray calc_volumes(const nb::object& frame)
        {
            auto* run = std::get_if<RhfRun>(&run_);
            if (!run)
                throw std::invalid_argument("TS calc_volumes requires RHF");
            return to_vector_array(run->invoke(frame, [&](auto& work) { return run->solver.calc_volumes(work); }));
        }

        auto calc_energy(const nb::object& frame)
        {
            // Frame exchange can fail before the native TS calculation begins.
            result_ready_ = false;
            auto* run = std::get_if<RksRun>(&run_);
            if (!run)
                throw std::invalid_argument("TS calc_energy requires RKS");
            auto result = run->run(frame);
            result_ready_ = true;
            return result;
        }

        ForceArray calc_forces(const nb::object& frame)
        {
            result_ready_ = false;
            auto result = std::visit(
                [&](auto& run) { return run.invoke(frame, [&](auto& work) { return run.solver.calc_forces(work); }); },
                run_);
            result_ready_ = true;
            return to_force_array({result.forces.data(), result.forces.size()});
        }

        [[nodiscard]] const Correction& correction() const
        {
            if (std::holds_alternative<RksRun>(run_) && !result_ready_)
                throw std::logic_error("TS requires a successful calc_energy or calc_forces call");
            return solver().correction();
        }

        [[nodiscard]] VectorArray column(double TS::Atom::* field) const
        {
            const auto& atoms = correction().atoms;
            std::vector<double> values(atoms.size());
            std::ranges::transform(atoms, values.begin(), field);
            return to_vector_array(values);
        }

      private:
        std::variant<RhfRun, RksRun> run_;
        bool result_ready_ = false;
    };

    nb::class_<Handle> ts(
        m, "TkatchenkoScheffler",
        "Post-SCF dispersion for isolated H, C and O molecules. Use vacuum STO-3G RHF for "
        "volumes and relaxed forces or neutral Fine-grid PBE/STO-3G RKS for energy and relaxed forces.");
    nb::class_<Atom>(ts, "Atom", "Hirshfeld ratio and scaled parameters in Frame order.")
        .def_ro("volume", &Atom::volume, "Dimensionless third-moment ratio.")
        .def_ro("alpha", &Atom::alpha, "Polarizability [Bohr³].")
        .def_ro("c6", &Atom::c6, "Dispersion coefficient [Ha Bohr⁶].")
        .def_ro("radius", &Atom::radius, "Effective radius [Bohr].")
        .def_ro("adjoint", &Atom::adjoint, "Derivative of the TS energy with respect to the volume ratio [Ha].");
    nb::class_<Correction>(ts, "Correction", "Dispersion contribution without the bare reference energy.")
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
        .def(nb::init<RKSHandle&, double, double>(), nb::arg("ks"), nb::arg("sr"), nb::arg("damping"),
             nb::keep_alive<1, 2>(), "Retain the RKS reference for subsequent energy and force calculations.")
        .def_prop_ro(
            "sr", [](const Handle& self) { return self.solver().sr(); }, "Dimensionless radius scale.")
        .def_prop_ro(
            "damping", [](const Handle& self) { return self.solver().damping(); }, "Dimensionless Fermi steepness.")
        .def("calc_volumes", &Handle::calc_volumes, nb::arg("frame"), nb::rv_policy::move,
             "Solve vacuum STO-3G RHF for unboxed H/C/O and return dimensionless Hirshfeld volume ratios "
             "in Frame order. Writes the bare RHF energy in Frame units and leaves the TS force snapshot unchanged.")
        .def("calc_forces", &Handle::calc_forces, nb::arg("frame"),
             "Solve RHF or PBE RKS on an unboxed Frame and return relaxed total forces (N, 3) [eV/Å]. "
             "Write total energy and forces in Frame units.")
        .def_prop_ro("correction", &Handle::correction, nb::rv_policy::copy,
                     "Independent snapshot of the last successful RHF correction or current RKS correction.")
        .def("calc_energy", &Handle::calc_energy, nb::arg("frame"),
             "Return the corrected EnergyResult [Ha] and write total energy in Frame units. "
             "The reference keeps the bare energy. No TS potential or forces are computed. "
             "A failed call invalidates this object's results, including on Frame conversion errors.")
        .def_prop_ro(
            "correction_ha",
            [](const Handle& self) { return self.correction().total.energy / ATV::units::kHartreeInEv; },
            "Dispersion energy [Ha].")
        .def_prop_ro(
            "volume_ratios", [](const Handle& self) { return self.column(&TS::Atom::volume); }, nb::rv_policy::move,
            "Hirshfeld third-moment ratios in Frame order.")
        .def_prop_ro(
            "c6", [](const Handle& self) { return self.column(&TS::Atom::c6); }, nb::rv_policy::move,
            "Scaled atomic dispersion coefficients [Ha Bohr^6] in Frame order.")
        .def_prop_ro(
            "volume_derivatives_ha", [](const Handle& self) { return self.column(&TS::Atom::adjoint); },
            nb::rv_policy::move,
            "Partial derivatives of the TS energy [Ha] with respect to each volume ratio in Frame order.");
}
