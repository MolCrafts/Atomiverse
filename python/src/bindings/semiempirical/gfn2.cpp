/// @file python/src/bindings/semiempirical/gfn2.cpp
/// @brief GFN2-xTB and sTDA-xTB.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/stda_xtb.h"

using namespace ATV;

void bind_gfn2(nb::module_& m)
{
    using cpu::semiempirical::CPCMX;
    using cpu::semiempirical::DftbBoundary;
    nb::class_<CPCMX>(m, "CPCMX", "CPCM-X free energy in water at 298.15 K (1 M gas and solution).")
        .def(nb::init<std::string_view>(), nb::arg("solvent"))
        .def_prop_ro("solvent", &CPCMX::solvent);
    using cpu::semiempirical::GFN2;
    nb::class_<GFN2, cpu::Component> gfn2(
        m, "GFN2",
        "Open shells at finite temperature use separate alpha and beta chemical potentials. "
        "Set electronic_temperature [K] for Helmholtz free energy, forces and periodic stress. Default: "
        "H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I GFN2-xTB at 0 K. Li, B, Na, Cl, Br and I require an isolated molecule "
        "without solvation or spin polarization. Set multiplicity to one plus the number of unpaired electrons. "
        "Standalone calls supply neighbors. On a driver, register a NeighborList whose cutoff in run units "
        "covers every unwrapped molecular distance at every step, excluding skin. "
        "Use positive skin at equality or give the cutoff extra margin. "
        "Use spin_scale=1 for collinear molecular spin polarization. Zero shares spatial orbitals. "
        "Lattice mode requires zero scale and a neutral singlet in a 3D periodic cell at Gamma.");
    gfn2.def(nb::init<int, int, DftbBoundary, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("boundary") = DftbBoundary::cluster, nb::arg("spin_scale") = 0.)
        .def(nb::init<int, int, DftbBoundary, double, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("boundary") = DftbBoundary::cluster, nb::arg("spin_scale") = 0., nb::kw_only(),
             nb::arg("electronic_temperature"))
        .def_prop_ro("electronic_temperature", &GFN2::electronic_temperature, "Electronic temperature [K].")
        .def("set_spin_polarization", &GFN2::set_spin_polarization, nb::arg("scale"),
             "Replace the dimensionless shell spin coupling at fixed multiplicity. "
             "Use 1 for full molecular spin polarization or 0 to share spatial orbitals.")
        .def(
            "last_dipole", [](const GFN2& method) { return to_vector_array(method.last_dipole()); },
            "Converged cluster dipole about the input origin [e·Bohr], x, y, z.")
        .def(
            "last_quadrupole", [](const GFN2& method) { return to_vector_array(method.last_quadrupole()); },
            "Traceless cluster quadrupole about the input origin [e·Bohr²], xx, xy, yy, xz, yz, zz.")
        .def_prop_ro("spin_scale", &GFN2::spin_scale, "Dimensionless shell spin coupling.")
        .def_prop_ro("boundary", &GFN2::boundary)
        .def_prop_ro("multiplicity", &GFN2::multiplicity, "Spin multiplicity 2S+1.")
        .def_prop_ro("charge", &GFN2::charge, "Net molecular charge [e].")
        .def("set_electric_field", &GFN2::set_electric_field, nb::arg("field"),
             "Replace the static Cartesian electric field [Eh/(e·Bohr)] at the input coordinate origin. "
             "Pass (0, 0, 0) to remove it. Nonzero fields require cluster boundary.")
        .def_prop_ro("electric_field", &GFN2::electric_field, "Uniform electric field [Eh/(e·Bohr)], initially zero.");
    gfn2.def(
            "last_density_matrix",
            [](const GFN2& method) {
                const auto p = method.last_density_matrix();
                return to_matrix_array({p.data(), p.size()}, p.shape()[0], p.shape()[1]);
            },
            "Copy of the converged molecular AO density [e], summed over spins in overlap order.")
        .def(
            "last_overlap_matrix",
            [](const GFN2& method) {
                const auto& s = method.last_overlap_matrix();
                return to_matrix_array({s.data(), s.size()}, s.shape()[0], s.shape()[1]);
            },
            "Copy of the dimensionless molecular AO overlap in Frame order, then s, x, y, z, "
            "x²−y², x²+y²−2z², xy, xz, yz for the shells present.");
    bind_last_bond_orders(gfn2);
    gfn2.def("set_solvation", &GFN2::set_solvation, nb::arg("model").none(),
             "Use ALPB or fitted GBSA during molecular SCC, CPCMX for energies with integer occupations, "
             "or None for vacuum. CPCM-X gradients are unavailable.")
        .def_prop_ro("solvation", &GFN2::solvation, nb::rv_policy::copy)
        .def("last_gas_energy", &GFN2::last_gas_energy, "CPCM-X gas energy in Frame units.")
        .def("last_screened_energy", &GFN2::last_screened_energy, "CPCM-X conductor energy in Frame units.")
        .def("last_solvation_energy", &GFN2::last_solvation_energy,
             "ALPB or GBSA energy at the accepted density or CPCM-X solution minus gas energy in Frame units.");
    bind_scc_controls(gfn2);
    bind_entries(gfn2);
    bind_cell_stress(gfn2);
    bind_last_results(gfn2);
    bind_last_scc(gfn2);
    gfn2.def(
            "last_orbital_energies", [](const GFN2& method) { return to_vector_array(method.last_orbital_energies()); },
            "Ascending levels [eV], alpha for separate spin channels. Owned copy, empty without a result.")
        .def(
            "last_alpha_orbital_energies",
            [](const GFN2& method) { return to_vector_array(method.last_alpha_orbital_energies()); },
            "Ascending alpha levels [eV]. Owned copy, empty without a result.")
        .def(
            "last_beta_orbital_energies",
            [](const GFN2& method) { return to_vector_array(method.last_beta_orbital_energies()); },
            "Ascending beta levels [eV], equal to alpha for shared orbitals. Owned copy, empty without a result.")
        .def("last_homo_lumo_gap", &GFN2::last_homo_lumo_gap,
             "Gap [eV] at the integer alpha count before smearing. NaN without a spectrum or frontier pair.")
        .def("last_alpha_homo_lumo_gap", &GFN2::last_alpha_homo_lumo_gap,
             "Alpha gap [eV] before smearing. NaN without both alpha frontier levels.")
        .def("last_beta_homo_lumo_gap", &GFN2::last_beta_homo_lumo_gap,
             "Beta gap [eV] before smearing. NaN without both beta frontier levels.");
    bind_last_thermal(gfn2);
    gfn2.def(
            "last_alpha_occupations",
            [](const GFN2& method) { return to_vector_array(method.last_alpha_occupations()); },
            "Alpha occupations [e] in orbital energy order, with the count fixed by charge and multiplicity.")
        .def(
            "last_beta_occupations", [](const GFN2& method) { return to_vector_array(method.last_beta_occupations()); },
            "Beta occupations [e] in orbital energy order, with the count fixed by charge and multiplicity.");

    using cpu::semiempirical::StdaXtb;
    using cpu::semiempirical::StdaXtbResult;
    nb::class_<StdaXtbResult>(m, "StdaXtbResult", "Vertical singlet sticks and selected configurations.")
        .def_prop_ro("pair_occ", &StdaXtbResult::pair_occ, "Zero-based occupied MO indices, primary pairs first.")
        .def_prop_ro("pair_virt", &StdaXtbResult::pair_virt, "Zero-based virtual MO indices in the full basis.")
        .def_prop_ro("n_primary", &StdaXtbResult::n_primary, "Pair count before perturbative promotion.")
        .def_prop_ro("gap_ev", &StdaXtbResult::gap_ev, "Shifted gaps [eV] in selected pair order.")
        .def_prop_ro("energy_ev", &StdaXtbResult::energy_ev, "Ascending excitation energies [eV].")
        .def_prop_ro("oscillator_strength", &StdaXtbResult::oscillator_strength,
                     "Dimensionless strengths including dark roots.")
        .def_prop_ro("residual_ha", &StdaXtbResult::residual_ha, "Residual norm per root [Ha].");
    nb::class_<StdaXtb>(m, "StdaXtb",
                        "Prepare isolated neutral H/C/N/O closed-shell singlets at 0 K from a Frame snapshot.")
        .def(
            "__init__",
            [](StdaXtb* self, nb::object frame_obj, double cutoff, double threshold) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                new (self) StdaXtb(work, cutoff, threshold);
            },
            nb::arg("frame"), nb::arg("energy_cutoff_ev"), nb::arg("pt_threshold_ha") = 1e-4,
            "Use a positive cutoff [eV] and nonnegative PT2 promotion threshold [Ha]. Leaves the Frame unchanged.")
        .def_prop_ro("energy_cutoff_ev", &StdaXtb::energy_cutoff_ev, "Inclusive upper energy bound [eV].")
        .def_prop_ro("pt_threshold_ha", &StdaXtb::pt_threshold_ha, "PT2 promotion threshold [Ha].")
        .def("solve", &StdaXtb::solve, nb::arg("n_states"), nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest positive singlets through the cutoff. Raises ValueError for unavailable counts.");
}
