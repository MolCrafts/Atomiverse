/// @file python/src/bindings/semiempirical/dftb0.cpp
/// @brief DFTB0.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/dftb0.h"

using namespace ATV;

void bind_dftb0(nb::module_& m)
{
    using cpu::semiempirical::DFTB0;
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbSkSet;

    nb::class_<DFTB0, cpu::Component> dftb0(
        m, "DFTB0",
        "Spin-unpolarized tight binding for H/C/N/O with mio-1-1 (default) or 3ob-3-1. "
        "For closed-shell molecular ions, pass charge in e. A lattice must be neutral. "
        "At 0 K it needs an even electron count and a global gap above 1e-8 Hartree. "
        "Both tables support Fermi-Dirac filling at positive temperature.");
    dftb0
        .def(nb::init<DftbBoundary, DftbSkSet, int, double>(), nb::arg("boundary") = DftbBoundary::cluster,
             nb::arg("sk_set") = DftbSkSet::MioSketch, nb::kw_only(), nb::arg("charge") = 0,
             nb::arg("electronic_temperature") = 0.,
             "Positive electronic_temperature [K] selects Fermi-Dirac filling at fixed electron count "
             "with one chemical potential across the mesh. Only a thermal lattice permits an odd count. "
             "Energy, forces and lattice stress then refer to the Mermin free energy. In a driver register a full "
             "NeighborList covering neighbor_cutoff.")
        .def_prop_ro("device", [](const DFTB0&) { return "cpu"; })
        .def_prop_ro("charge", &DFTB0::charge, "Molecular charge in e. Positive removes electrons. Default zero.")
        .def_prop_ro("electronic_temperature", &DFTB0::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("sk_set", &DFTB0::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("neighbor_cutoff", &DFTB0::neighbor_cutoff,
                     "Cluster reach in Å, available before build. Zero for neutral mio clusters at 0 K. "
                     "For lattices, zero until prepared, then in Frame length units. A full list with "
                     "6 Å for mio or 7.4 Å for 3ob covers all images within the table range.")
        .def_prop_ro("boundary", &DFTB0::boundary, "Cluster or lattice Hamiltonian.")
        .def("set_k_points", &DFTB0::set_k_points, nb::arg("k_points"),
             "Select a Monkhorst-Pack mesh. Clusters accept only an unshifted 1x1x1 mesh at Gamma.")
        .def_prop_ro("k_points", &DFTB0::k_points, nb::rv_policy::copy, "Mesh, Gamma by default.")
        .def("last_stress", &DFTB0::last_stress, "Intensive tensor in Frame pressure units, zero when unrequested.")
        .def(
            "last_eigenvalues",
            [](const DFTB0& self) {
                const auto rows = self.last_eigenvalues();
                const auto cols = rows.empty() ? 0 : rows.front().size();
                std::vector<double> values;
                values.reserve(rows.size() * cols);
                for (const auto& row : rows)
                    values.insert(values.end(), row.begin(), row.end());
                return to_matrix_array(values, rows.size(), cols);
            },
            "Sampled k points by ascending band, in Frame energy units.");
    bind_entries(dftb0);
    bind_last_results(dftb0);
    bind_last_thermal(dftb0);
    bind_cell_stress(dftb0);
}
