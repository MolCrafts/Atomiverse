/// @file python/src/bindings/semiempirical/dftb3.cpp
/// @brief DFTB3.
#include "dftb3_bindings.h"

using namespace ATV;

void bind_dftb3(nb::module_& m)
{
    using cpu::semiempirical::DFTB3;
    using cpu::semiempirical::TdDftbChannel;
    m.attr("k3obHubbardDerivsHa") = nb::cast(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
    nb::class_<DFTB3> dftb3(m, "DFTB3",
                            "Threeob frames containing P or S use s, p and d orbitals on those atoms "
                            "and the published Hubbard derivatives unless explicitly overridden. "
                            "For a mounted P or S lattice register a full NeighborList even at Gamma. "
                            "For CHNO choose threeob for a cluster (default) or lattice Ewald "
                            "(Gamma by default). For ions pass charge in e (positive removes electrons). "
                            "Use multiplicity > 1 and set_spin for open-shell threeob molecules at 0 K. "
                            "For closed-shell molecules and ions or neutral lattices, pass "
                            "electronic_temperature [K] to obtain Mermin free energy and its derivatives. "
                            "Ions, open shells and systems with an explicit "
                            "temperature use the published Hubbard derivatives. Otherwise call "
                            "set_hubbard_derivatives. "
                            "For a lattice, calc_stress uses the sampling set by set_k_points. "
                            "Both 3ob boundaries use hydrogen damping with exponent 4.0 by default. "
                            "MD, Minimize, MC and Hessian borrow the method via set_evaluator. "
                            "Give NEB one method per image. "
                            "Call set_hydrogen_damping(3.5) or set_hydrogen_damping(None). Pass the "
                            "method to Evaluate.set_evaluator for a driver run. "
                            "Changing the Hamiltonian or k points clears all last_* results until the next "
                            "calculation. Rejected settings preserve them.");
    bind_dftb3_charge(dftb3);
    bind_dftb3_periodic(dftb3);
    bind_dftb3_spin(dftb3);
    bind_dftb3_third_order(m, dftb3);
    dftb3.def_prop_ro("electronic_temperature", &DFTB3::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("sk_set", &DFTB3::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("boundary", &DFTB3::boundary, "Cluster or periodic lattice. MioSketch requires Gamma.")
        .def_prop_ro("neighbor_cutoff", &DFTB3::neighbor_cutoff,
                     "Periodic SCC and D3 cutoff [Å]. Open shells also need a list spanning the molecule.")
        .def("set_hydrogen_damping", &DFTB3::set_hydrogen_damping, nb::arg("exponent").none(),
             "Set a finite positive exponent for 3ob X-H and H-H screening (default 4.0) in clusters or lattices. "
             "Pass None to keep full third order without damping. MioSketch accepts only None.")
        .def_prop_ro("hydrogen_damping", &DFTB3::hydrogen_damping, "Dimensionless damping exponent or None.")
        .def("set_hubbard_derivatives", &DFTB3::set_hubbard_derivatives, nb::arg("derivatives_ha"),
             "Set the Hubbard derivatives by atomic number [Ha]. Every element of the "
             "frame needs one. Use k3obHubbardDerivsHa for 3ob. Only a threeob cluster accepts "
             "an explicit table of 96 zeros for the second-order limit.")
        .def_prop_ro("hubbard_du_ha", &DFTB3::hubbard_du_ha,
                     "Hubbard derivatives by atomic number [Ha], or None until a table is set.")
        .def(
            "td_casida",
            [](const DFTB3& self, nb::object frame_obj, int n_states, int n_occ_window, int n_virt_window,
               TdDftbChannel channel) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.td_casida(work, n_states, n_occ_window, n_virt_window, channel);
            },
            nb::arg("frame"), nb::arg("n_states"), nb::arg("n_occ_window") = 0, nb::arg("n_virt_window") = 0,
            nb::arg("channel") = TdDftbChannel::singlet,
            "Return the lowest excitations [eV] of a neutral closed-shell threeob molecule at 0 K. "
            "Singlets use the SCC charge Hessian. Triplets require set_spin and have zero dipole strength. "
            "Uses Frame lengths and preserves the Frame and last results. Windows count frontier orbitals "
            "(0 means all, 512 pairs maximum). A zero or negative squared excitation energy raises RuntimeError.")
        .def(
            "last_orbital_energies",
            [](const DFTB3& method) { return to_vector_array(method.last_orbital_energies()); },
            "Copy ordered restricted 3ob molecular levels in Frame energy units (electronic: eV). "
            "Empty without an accepted spectrum. last_occupations() gives matching populations [e].")
        .def("last_homo_lumo_gap", &DFTB3::last_homo_lumo_gap,
             "For N electrons, level N/2 + 1 minus level N/2 (one-based) in Frame energy units (electronic: eV). "
             "Uses the same indices for thermal filling. None without a spectrum or a virtual level.")
        .def("last_e2", &DFTB3::last_e2, "Quadratic SCC energy in the units of last_energy().")
        .def("last_e3", &DFTB3::last_e3, "Cubic SCC energy in the units of last_energy().");
    bind_scc_controls(dftb3);
    bind_entries(dftb3);
    bind_last_results(dftb3);
    bind_last_scc(dftb3);
    bind_last_thermal(dftb3);
    dftb3
        .def("set_dispersion", &DFTB3::set_dispersion, nb::arg("d3").none(),
             "Add D3(BJ) energy, forces and lattice stress for threeob. Match periodic to the boundary or pass None.")
        .def_prop_ro("dispersion", &DFTB3::dispersion, nb::rv_policy::copy, "DftbD3 parameters or None.");
}
