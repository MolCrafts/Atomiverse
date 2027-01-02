/// @file
/// @brief Range separation, shell charges and on-site corrections.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_dftb2_corrections(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("set_range_separation", &DFTB2::set_range_separation, nb::arg("omega").none(),
             "calc_forces includes analytic long-range exchange derivatives in Frame units. "
             "Switch a restricted mio cluster to OB2 base LC-DFTB (omega=0.3 per Bohr), or restore mio with None.")
        .def_prop_ro("range_separation", &DFTB2::range_separation, "Inverse screening length [1/Bohr], or None.")
        .def("last_e_exchange", &DFTB2::last_e_exchange, "Long-range exchange in Frame energy units.")
        .def("last_homo_lumo_gap", &DFTB2::last_homo_lumo_gap, "LC HOMO-LUMO gap in Frame energy units, or None.")
        .def("set_shell_resolved_scc", &DFTB2::set_shell_resolved_scc, nb::arg("enabled"),
             "Mix mio cluster charge fluctuations by valence shell, independently of spin resolution. "
             "In a driver, use a full NeighborList covering every pair on one rank. Periodic copies count "
             "once per atom. Supply continuous coordinates or wrapped coordinates with image flags.")
        .def_prop_ro("shell_resolved_scc", &DFTB2::shell_resolved_scc, "Whether SCC resolves valence shells.")
        .def("last_shell_populations", &DFTB2::last_shell_populations,
             "Gross Mulliken populations [e] by atom, s then p (only s for H). Available with shell SCC or FLL.")
        .def("set_hubbard_correction", &DFTB2::set_hubbard_correction, nb::arg("blocks"),
             "Self-consistent FLL for restricted mio H/C/N/O clusters with integer or Fermi occupations. "
             "Map atomic number to ('s', 'p' or 'sp', U-J in eV). Use {} to disable. Enables last_shell_populations().")
        .def_prop_ro("hubbard_correction", &DFTB2::hubbard_correction, nb::rv_policy::copy,
                     "Selected FLL blocks and U-J [eV] by atomic number.")
        .def("set_onsite_correction", &DFTB2::set_onsite_correction, nb::arg("rows").none(),
             "Supply DftbOnsiteIntegral rows [Ha] for every element or None to disable. Both ss entries must be zero. "
             "Use mio with atomic SCC. Open-shell clusters require set_spin and 0 K. "
             "Lattices require a neutral singlet Gamma cell at 0 K. Only cells supply stress. "
             "Excludes LC, U, periodic D3, band paths and TD response. "
             "Above 0 K the blocks use Fermi occupations and forces differentiate the Mermin free energy. "
             "The SCC tolerance applies to each block entry and each atomic charge (block trace change). "
             "Reapplying the same integrals in any row order preserves the last results.")
        .def_prop_ro("onsite_correction", &DFTB2::onsite_correction, nb::rv_policy::copy,
                     "Copy of the on-site integral rows [Hartree], or None.");
}
