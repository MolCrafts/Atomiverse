/// @file python/src/bindings/semiempirical/dftb2.cpp
/// @brief DFTB2 with its bands and its time-dependent form.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

using namespace ATV;

void bind_dftb2(nb::module_& m)
{
    using cpu::semiempirical::DFTB2;
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbD3;
    using cpu::semiempirical::DftbD4;
    using cpu::semiempirical::DftbOnsiteIntegral;
    using cpu::semiempirical::DftbSkSet;
    using cpu::semiempirical::SlaterKosterSet;
    using cpu::semiempirical::TdDftbChannel;
    using cpu::semiempirical::TdDftbResult;
    using cpu::semiempirical::basis_data::DftbSpinConstant;

    nb::enum_<TdDftbChannel>(m, "TdDftbChannel", "Closed-shell TD-DFTB spin symmetry.")
        .value("singlet", TdDftbChannel::singlet)
        .value("triplet", TdDftbChannel::triplet);
    nb::class_<TdDftbResult>(m, "TdDftbResult", "Vertical excitations in eV. Matrices are flat row-major lists.")
        .def_ro("energy_ev", &TdDftbResult::energy_ev)
        .def_ro("oscillator_strength", &TdDftbResult::oscillator_strength)
        .def_ro("transition_dipole", &TdDftbResult::transition_dipole)
        .def_ro("ks_gap_ev", &TdDftbResult::ks_gap_ev)
        .def_ro("pair_occ", &TdDftbResult::pair_occ)
        .def_ro("pair_virt", &TdDftbResult::pair_virt)
        .def_ro("transition_charge", &TdDftbResult::transition_charge)
        .def_ro("casida_ev2", &TdDftbResult::casida_ev2)
        .def_ro("bloch_transition_charge", &TdDftbResult::bloch_transition_charge, "Mesh charges [e], pair by atom.")
        .def_ro("bloch_casida_ev2", &TdDftbResult::bloch_casida_ev2, "Hermitian mesh response [eV²], pair by pair.")
        .def_ro("pair_k_frac", &TdDftbResult::pair_k_frac, "Three fractional k coordinates per mesh pair.")
        .def_ro("pair_k_weight", &TdDftbResult::pair_k_weight, "Unfolded point weight per mesh pair.")
        .def_ro("n_pair", &TdDftbResult::n_pair)
        .def_ro("n_atoms", &TdDftbResult::n_atoms)
        .def_ro("channel", &TdDftbResult::channel)
        .def_ro("coupling_scale", &TdDftbResult::coupling_scale);

    // No Python base: DFTB2's cpu::Component base is not its first base
    // (Driver<scc::Phase> is), and the binding's base cast applies no pointer
    // offset. Drivers take it through concrete DFTB2& setters instead.
    nb::class_<DFTB2> dftb2(m, "DFTB2",
                            "SCC-DFTB2 (self-consistent-charge density-functional tight binding) "
                            "for H/C/N/O — Elstner et al., Phys. Rev. B 58, 7260 (1998). A "
                            "tight-binding valence Hamiltonian built from tabulated two-centre "
                            "integrals, with the atomic charges relaxed self-consistently. Costs "
                            "roughly a thousandth of a Gaussian-basis DFT solve and agrees with "
                            "reference energies on the same parameter set.\n\n"
                            "For mio clusters with atomic SCC and atomic spin, P and S use s, p and d orbitals. "
                            "See required mio-1-1 citations in benchmarks/perf/semiempirical/MIO.md.\n\n"
                            "SK set, boundary, charge, multiplicity and temperature are given at "
                            "construction, the other settings through the set_* methods. The same "
                            "object is a force source for MD and geometry optimisation.");
    dftb2
        .def(nb::init<SlaterKosterSet, DftbBoundary, int, int, double>(), nb::arg("sk_set"), nb::arg("boundary"),
             nb::arg("charge") = 0, nb::arg("multiplicity") = 1, nb::arg("electronic_temperature") = 0.,
             "Use imported SKF tables for a closed-shell cluster. Charge in e, temperature in K.")
        .def(nb::init<DftbSkSet, DftbBoundary, int, int, double>(), nb::arg("sk_set"),
             nb::arg("boundary") = DftbBoundary::lattice, nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.,
             "Construct with the Slater-Koster parameter set (DftbSkSet.mio "
             "or DftbSkSet.threeob), the boundary, net molecular charge [e], "
             "spin multiplicity 2S+1 and electronic_temperature [K]. A "
             "declared cell counts as a lattice, so an isolated molecule must "
             "say boundary=cluster. A positive temperature needs a "
             "mio cluster with fixed spin counts or a "
             "closed shell. Periodic mio and threeob share one chemical potential across k points. "
             "For thermal open shells call set_spin(kDftbSpinConstantsPbeHa) before evaluation. "
             "Each spin has its own chemical potential. last_occupations() gives all alpha "
             "then all beta orbitals in increasing energy order within each spin [0 to 1 e]. "
             "For threeob, positive charge removes electrons and negative charge "
             "adds them. The singlet count must be even and fit the basis. At positive temperature "
             "energy, forces and stress use the Mermin free energy at fixed electron count. "
             "Open-shell threeob molecules need set_spin at 0 K. In a driver, register a full "
             "NeighborList covering the molecule. Standalone calls provide their own list. "
             "A threeob lattice must be neutral and closed-shell. It uses undamped second-order "
             "SCC and needs a full NeighborList in a driver. Use set_k_points to sample threeob "
             "beyond the default Gamma point.")
        .def_prop_ro("neighbor_cutoff", &DFTB2::neighbor_cutoff, "Maximum periodic 3ob and D3 cutoff [Å].")
        .def_prop_ro("sk_set", &DFTB2::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("boundary", &DFTB2::boundary, "Cluster or lattice Hamiltonian (see DftbBoundary).")
        .def_prop_ro("charge", &DFTB2::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &DFTB2::multiplicity,
                     "Spin multiplicity 2S+1. Anything but 1 runs the collinear "
                     "spin-polarized path and needs the constants of set_spin.")
        .def_prop_ro("electronic_temperature", &DFTB2::electronic_temperature, "Electronic temperature [K].")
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
             "Self-consistent FLL for restricted mio H/C/N/O clusters at 0 K. Map atomic number to "
             "('s', 'p' or 'sp', U-J in eV). Use {} to disable. Enables last_shell_populations().")
        .def_prop_ro("hubbard_correction", &DFTB2::hubbard_correction, nb::rv_policy::copy,
                     "Selected FLL blocks and U-J [eV] by atomic number.")
        .def("set_onsite_correction", &DFTB2::set_onsite_correction, nb::arg("rows").none(),
             "Supply DftbOnsiteIntegral rows [Ha] for every element or None to disable. Both ss entries must be zero. "
             "Restricted mio clusters with atomic SCC only. Excludes LC, U, periodic D3, stress and TD response. "
             "Above 0 K the blocks use Fermi occupations and forces differentiate the Mermin free energy. "
             "The SCC tolerance applies to each block entry and each atomic charge (block trace change). "
             "Reapplying the same integrals in any row order preserves the last results.")
        .def_prop_ro("onsite_correction", &DFTB2::onsite_correction, nb::rv_policy::copy,
                     "Copy of the on-site integral rows [Hartree], or None.")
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
             "With u_eff, calc_stress requires a Gamma-only lattice and includes the "
             "response of the SCC charges. An omitted argument is off.")
        .def_prop_ro("spin_w_ha", &DFTB2::spin_w_ha, "Spin constants per element [Hartree].")
        .def_prop_ro("shell_resolved_spin", &DFTB2::shell_resolved_spin,
                     "Whether open shells resolve the spin by shell.")
        .def_prop_ro("u_eff", &DFTB2::u_eff, "Effective Hubbard parameter per atomic number [eV].")
        .def("set_k_points", &DFTB2::set_k_points, nb::arg("k_points"),
             "Sample the Brillouin zone on a MonkhorstPack mesh. More than Gamma "
             "for a collinear open shell needs mio with boundary=lattice. "
             "Any mesh change clears the last results and SCC convergence status.")
        .def_prop_ro("k_points", &DFTB2::k_points, nb::rv_policy::copy, "Monkhorst-Pack mesh; Gamma by default.")
        .def("set_solvation", &DFTB2::set_solvation, nb::arg("solvent").none(),
             "Couple GBSA to the molecular SCC loop. None restores vacuum.")
        .def_prop_ro("solvation", &DFTB2::solvation, nb::rv_policy::copy, "GBSA parameters or None.")
        .def("last_e_gb", &DFTB2::last_e_gb, "Electrostatic reaction energy in Frame energy units.")
        .def("last_e_surface", &DFTB2::last_e_surface, "Cavity surface energy in Frame energy units.")
        .def(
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
            "Columns are ascending eigenvalues in Frame energy units, alpha then beta for open shells. No Fermi shift.")
        .def(
            "set_dispersion", [](DFTB2& self, DftbD4 d4) { self.set_dispersion(d4); }, nb::arg("d4"),
            "Replace any previous correction with molecular D4(BJ). Read resolved parameters from dispersion.")
        .def("set_dispersion", &DFTB2::set_dispersion, nb::arg("d3").none(),
             "Add the DFT-D3(BJ) correction with the given DftbD3 parameters; None removes it.")
        .def_prop_ro("dispersion", &DFTB2::dispersion, nb::rv_policy::copy, "DftbD3 or DftbD4 parameters, or None.")
        .def("set_electric_field", &DFTB2::set_electric_field, nb::arg("vector"),
             "Apply a uniform field [V/Å] during cluster SCC. The potential is zero at the Cartesian origin. "
             "Pass (0, 0, 0) to turn it off.")
        .def_prop_ro("electric_field", &DFTB2::electric_field, "Cartesian electric field [V/Å].")
        .def("set_external_potential", &DFTB2::set_external_potential, nb::arg("potential").none(),
             nb::arg("gradient").none() = nb::none(),
             "Set molecular electron energies [eV] and optional Cartesian gradients [eV/Å] in Frame row order. "
             "Negative values attract electrons. Resample after moving atoms. Forces and stress require gradients. "
             "Pass None to clear both arrays and keep the uniform field.")
        .def_prop_ro("external_potential", &DFTB2::external_potential, "Electron energies [eV] or None.")
        .def_prop_ro("external_potential_gradient", &DFTB2::external_potential_gradient,
                     "Cartesian derivatives [eV/Å] or None.")
        .def("set_ewald", &DFTB2::set_ewald, nb::arg("cutoff"), nb::arg("accuracy") = 1e-8,
             "Set the real-space cutoff [Å] and the relative accuracy in (0, 1) "
             "of the periodic charge kernel. The energy does not depend on the "
             "cutoff, only the split of the work.")
        .def_prop_ro("ewald_cutoff", &DFTB2::ewald_cutoff, "Real-space Ewald cutoff [Å].")
        .def_prop_ro("ewald_accuracy", &DFTB2::ewald_accuracy, "Relative Ewald accuracy.")
        .def("set_predictor", &DFTB2::set_predictor, nb::arg("order") = 3,
             "Extrapolate the starting charges from previous solves (Kolafa "
             "ASPC). Along a trajectory the converged Mulliken charges are a "
             "smooth function of time, so earlier steps predict the next "
             "one. This changes WHERE THE SCC STARTS, never where it "
             "converges: the residual gate is untouched, so the energy is "
             "the same and only the iteration count moves — about 1.5x fewer "
             "under thermal MD. Off by default; a single point has no "
             "history to extrapolate from.")
        .def_prop_ro("predictor_order", &DFTB2::predictor_order, "Order of the armed predictor, or None.")
        .def("reset_predictor", &DFTB2::reset_predictor,
             "Drop the extrapolation history — after a geometry "
             "discontinuity or a restart. History also resets on its own "
             "when the atoms or a parameter of the Hamiltonian change.")
        .def(
            "td_casida",
            [](const DFTB2& self, nb::object frame_obj, int n_states, TdDftbChannel channel, int n_occ_window,
               int n_virt_window, double coupling_scale) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.td_casida(work, n_states, channel, n_occ_window, n_virt_window, coupling_scale);
            },
            nb::arg("frame"), nb::arg("n_states"), nb::arg("channel") = TdDftbChannel::singlet,
            nb::arg("n_occ_window") = 0, nb::arg("n_virt_window") = 0, nb::arg("coupling_scale") = 1.0,
            "Return the lowest closed-shell mio vertical excitations [eV] without "
            "writing to frame. Geometry uses Frame units (Å if unspecified). "
            "On insulating meshes only the Bloch arrays carry charges and response. Length-form optics are empty. "
            "Windows count frontier orbitals per k (0 means all, "
            "512 pairs maximum). Scale 0 gives bare gaps. Triplets require "
            "the constants of set_spin. A zero or negative squared excitation energy raises RuntimeError.")
        .def("last_e_band", &DFTB2::last_e_band,
             "Band-structure energy sum(w_k n_ki eps_ki). This and the other "
             "last_e_* terms use the units of last_energy().")
        .def("last_e_scc", &DFTB2::last_e_scc, "Second-order charge-fluctuation energy.")
        .def("last_e_rep", &DFTB2::last_e_rep,
             "Pair repulsive energy. Without +U, the electronic energy is "
             "d.last_internal_energy() - d.last_e_rep() - d.last_e_disp().")
        .def("last_e_u", &DFTB2::last_e_u, "FLL or equal-filling correction in the units of last_energy().")
        .def("last_e_disp", &DFTB2::last_e_disp, "D3(BJ) energy including optional ATM; 0 without a correction.")
        .def("last_stress", &DFTB2::last_stress,
             "Intensive cell stress of the last evaluation as returned by "
             "calc_stress(frame). Zero when stress was not requested.")
        .def(
            "last_cm5_charges", [](const DFTB2& self) { return to_vector_array(self.last_cm5_charges()); },
            "Net molecular CM5 charges [e] in Frame order, negative for electron excess. "
            "Each call returns a fresh float64 array, empty for lattices or without a valid result. "
            "last_charges() and the Frame retain Mulliken charges.")
        .def("last_mulliken_spin", &DFTB2::last_mulliken_spin,
             "Per-atom Mulliken spin population m = N_alpha - N_beta [e].");
    bind_scc_controls(dftb2);
    bind_cell_stress(dftb2);
    bind_entries(dftb2);
    bind_last_results(dftb2);
    bind_last_scc(dftb2);
    bind_last_thermal(dftb2);
}
