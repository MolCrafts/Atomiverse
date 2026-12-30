#pragma once

#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/xdm.h"
#include "basis_names.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <stdexcept>
#include <utility>
#include <vector>

template <class RKSHandle>
void bind_xdm(nb::module_& m)
{
    using namespace ATV::cpu::scf;
    using Coefficients = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::device::cpu>;
    using Energies = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::device::cpu>;
    struct Handle
    {
        XDM model;
        const RKSHandle* reference = nullptr;
    };
    nb::class_<Handle> xdm(m, "XDM",
                           "Isolated two-body XDM(BJ) for neutral closed-shell H/O molecules. "
                           "Uses STO-3G and PBE free volumes. The correction excludes density response.");
    nb::class_<XDM::Atom>(xdm, "Atom", "Atomic diagnostics in Frame order.")
        .def_ro("m1", &XDM::Atom::m1, "Squared dipole moment [Bohr²].")
        .def_ro("m2", &XDM::Atom::m2, "Squared quadrupole moment [Bohr⁴].")
        .def_ro("m3", &XDM::Atom::m3, "Squared octupole moment [Bohr⁶].")
        .def_ro("volume", &XDM::Atom::volume, "Hirshfeld volume [Bohr³].")
        .def_ro("alpha", &XDM::Atom::alpha, "Polarizability [Bohr³].")
        .def_ro("population", &XDM::Atom::population, "Electron population [e].");
    nb::class_<XDM::Pair>(xdm, "Pair", "Dispersion coefficients and damped radius.")
        .def_ro("c6", &XDM::Pair::c6, "C6 [Ha Bohr⁶].")
        .def_ro("c8", &XDM::Pair::c8, "C8 [Ha Bohr⁸].")
        .def_ro("c10", &XDM::Pair::c10, "C10 [Ha Bohr¹⁰].")
        .def_ro("radius", &XDM::Pair::radius, "BJ radius [Bohr].");
    xdm.def(
           "__init__",
           [](Handle* self, const RKSHandle& rks, double a1, double a2) {
               new (self) Handle{XDM(rks.method.basis(), a1, a2), &rks};
           },
           nb::arg("rks"), nb::arg("a1"), nb::arg("a2"), nb::keep_alive<1, 2>(),
           "Retain the RKS reference and use its basis, dimensionless BJ scale a1 and offset a2 [Å].")
        .def(
            "__init__",
            [](Handle* self, const std::string& basis, double a1, double a2) {
                new (self) Handle{XDM(basis_from_name(basis), a1, a2)};
            },
            nb::arg("basis"), nb::arg("a1"), nb::arg("a2"), "Use STO-3G, dimensionless BJ scale a1 and offset a2 [Å].")
        .def_prop_ro(
            "basis", [](const Handle& self) { return std::string(basis_set_name(self.model.basis())); },
            "Orbital basis name.")
        .def_prop_ro(
            "a1", [](const Handle& self) { return self.model.a1(); }, "Dimensionless BJ damping scale.")
        .def_prop_ro(
            "a2", [](const Handle& self) { return self.model.a2(); }, "BJ damping offset [Å].")
        .def(
            "calc_energy",
            [](Handle& self, const nb::object& frame, const RKSHandle* reference) {
                if (!reference)
                    reference = self.reference;
                if (!reference)
                    throw std::invalid_argument("XDM requires an RKS reference at construction or in calc_energy");
                const auto& method = reference->method;
                if (method.basis() != self.model.basis() || method.charge() != 0)
                    throw std::invalid_argument("XDM requires a neutral STO-3G reference");
                if (!method.ghost_atoms().empty())
                    throw std::invalid_argument("XDM requires an RKS reference without ghost atoms");
                if (!reference->completed || !method.has_result() || !method.converged())
                    throw std::runtime_error("XDM requires a converged RKS reference");
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                // A rigid translation preserves the AO overlap. Match the solved centers in Frame order too.
                const ATV::cpu::internal::OpenPositions open(work);
                const ShellList expected(AtomList(work), method.basis());
                const auto matches = [](const native::Shell& solved, const native::Shell& current) {
                    return solved.l == current.l && solved.cart == current.cart && solved.n_prim == current.n_prim &&
                           std::equal(solved.alpha, solved.alpha + solved.n_prim, current.alpha) &&
                           std::ranges::equal(solved.center, current.center, [](double center, double stored) {
                               constexpr double kRounding = std::numeric_limits<ATV::StorageReal>::epsilon();
                               return std::abs(center - stored) < 1e-8 + kRounding * std::abs(stored);
                           });
                };
                if (!std::ranges::equal(*method.result_handle().shells, expected.shells, matches))
                    throw std::invalid_argument("XDM requires the RKS geometry and atom order used in the solve");
                return self.model.calc_energy(work, method.determinant());
            },
            nb::arg("frame"), nb::arg("reference") = nb::none(),
            "Return the correction [Ha] for a supplied or retained RKS converged at this geometry in Frame order "
            "without ghost atoms. Leave Frame energy and forces unchanged.")
        .def(
            "calc_energy",
            [](Handle& self, const nb::object& frame, const Coefficients& occupied, const Energies& energies) {
                const auto n = occupied.shape(1);
                if (n != energies.shape(0) || !std::in_range<int>(n))
                    throw std::invalid_argument("XDM requires one orbital energy per occupied column");
                RealMatrix c = RealMatrix::from_shape({occupied.shape(0), n});
                RealVector eps = RealVector::from_shape({n});
                for (std::size_t j = 0; j < n; ++j)
                {
                    eps(j) = energies(j);
                    if (!std::isfinite(eps(j)))
                        throw std::invalid_argument("XDM requires finite orbital energies");
                    for (std::size_t i = 0; i < occupied.shape(0); ++i)
                        c(i, j) = occupied(i, j);
                }
                SlaterDeterminant det(std::move(c), std::move(eps), xt::ones<double>({n}), static_cast<int>(n));
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy_for_run(*ref, "electronic");
                return self.model.calc_energy(work, det);
            },
            nb::arg("frame"), nb::arg("occupied"), nb::arg("energies"),
            "Return the correction [Ha] for doubly occupied spatial orbitals (AO, MO) and energies (MO,) [Ha]. "
            "Use Frame order, O 1s, 2s, 2px, 2py, 2pz and H 1s in the raw STO-3G contraction convention. "
            "The caller must match the geometry. Leave Frame energy and forces unchanged.")
        .def_prop_ro(
            "fixed_forces",
            [](const Handle& self) {
                const auto forces = self.model.forces();
                if (forces.empty())
                    throw std::runtime_error("XDM fixed_forces requires a successful calc_energy call");
                std::vector<double> values;
                values.reserve(3 * forces.size());
                for (const auto& row : forces)
                    values.insert(values.end(), row.begin(), row.end());
                return to_matrix_array(values, forces.size(), 3);
            },
            nb::rv_policy::move,
            "Independent (N, 3) snapshot in Frame order [Ha/Bohr] from the last successful calc_energy call. "
            "Only the explicit pair forces at fixed coefficients and damping are included.")
        .def_prop_ro(
            "atoms",
            [](const Handle& self) {
                const auto atoms = self.model.atoms();
                return std::vector<XDM::Atom>(atoms.begin(), atoms.end());
            },
            "Independent snapshots from the last successful calculation.")
        .def(
            "pair", [](const Handle& self, std::size_t i, std::size_t j) { return self.model.pair(i, j); },
            nb::arg("i"), nb::arg("j"),
            "Return a pair by zero-based Frame indices. Diagonal terms are diagnostic only.");
}
