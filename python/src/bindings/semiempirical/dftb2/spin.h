/// @file
/// @brief Spin constants, shell resolution and effective Hubbard parameters.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_dftb2_spin(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;
    using ATV::cpu::semiempirical::basis_data::DftbSpinConstant;

    dftb2
        .def("set_spin", &DFTB2::set_spin, nb::arg("w_ha") = std::vector<DftbSpinConstant>{},
             nb::arg("shell_resolved") = false, nb::arg("u_eff") = std::array<double, 96>{},
             "Set the on-site spin and Hubbard parameters together. w_ha are the "
             "collinear spin constants per element [Hartree], needed for "
             "multiplicity != 1 and for triplet td_casida; "
             "kDftbSpinConstantsPbeHa fits both SK sets. The atomic spin energy "
             "uses the diagonal of the highest occupied shell (H W_ss, C/N/O "
             "W_pp); shell_resolved uses the full matrices, for open-shell mio "
             "and threeob "
             "clusters. u_eff is the DFTB+U parameter per atomic number [eV], for "
             "mio at 0 K. Changing the mesh or u_eff clears corrected results. "
             "On a mesh, the equal-filling correction applies once to the weighted "
             "Mulliken populations. Forces use central differences of the corrected energy. "
             "With u_eff, calc_stress requires a lattice and includes the "
             "response of the SCC charges at fixed fractional k points. An omitted argument is off.")
        .def_prop_ro("spin_w_ha", &DFTB2::spin_w_ha, "Spin constants per element [Hartree].")
        .def_prop_ro("shell_resolved_spin", &DFTB2::shell_resolved_spin,
                     "Whether open shells resolve the spin by shell.")
        .def_prop_ro("u_eff", &DFTB2::u_eff, "Effective Hubbard parameter per atomic number [eV].");
}
