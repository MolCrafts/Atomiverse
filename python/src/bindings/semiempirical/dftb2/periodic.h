/// @file
/// @brief Periodic sampling, band energies and Ewald settings.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_dftb2_k_points(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("set_k_points", &DFTB2::set_k_points, nb::arg("k_points"),
             "Sample the Brillouin zone on a MonkhorstPack mesh. More than Gamma "
             "for a collinear open shell needs mio with boundary=lattice. "
             "Any mesh change clears the last results and SCC convergence status.")
        .def_prop_ro("k_points", &DFTB2::k_points, nb::rv_policy::copy, "Monkhorst-Pack mesh; Gamma by default.");
}

inline void bind_dftb2_bands(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2.def(
        "bands",
        [](const DFTB2& self, const std::vector<std::array<double, 3>>& path) {
            std::vector<double> values;
            {
                nb::gil_scoped_release release;
                values = self.bands(path);
            }
            return to_matrix_array(values, path.size(), values.size() / path.size());
        },
        nb::arg("path"),
        "After calc_energy, evaluate fractional reciprocal points at fixed density. Rows follow path order. "
        "Columns are ascending eigenvalues in Frame energy units, alpha then beta for open shells. No Fermi shift.");
}

inline void bind_dftb2_ewald(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("set_ewald", &DFTB2::set_ewald, nb::arg("cutoff"), nb::arg("accuracy") = 1e-8,
             "Set the real-space cutoff [Å] and the relative accuracy in (0, 1) "
             "of the periodic charge kernel. The energy does not depend on the "
             "cutoff, only the split of the work.")
        .def_prop_ro("ewald_cutoff", &DFTB2::ewald_cutoff, "Real-space Ewald cutoff [Å].")
        .def_prop_ro("ewald_accuracy", &DFTB2::ewald_accuracy, "Relative Ewald accuracy.");
}
