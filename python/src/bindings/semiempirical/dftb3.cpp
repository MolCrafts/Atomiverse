/// @file python/src/bindings/semiempirical/dftb3.cpp
/// @brief DFTB3.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/dftb3.h"

using namespace ATV;

void bind_dftb3(nb::module_& m)
{
    using cpu::semiempirical::DFTB3;
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbSkSet;
    using cpu::semiempirical::DftbThirdOrder;
    nb::enum_<DftbThirdOrder>(m, "DftbThirdOrder")
        .value("full", DftbThirdOrder::full, "On-site and off-site cubic terms.")
        .value("diagonal", DftbThirdOrder::diagonal, "On-site cubic terms only.");
    m.attr("k3obHubbardDerivsHa") = nb::cast(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
    nb::class_<DFTB3> dftb3(m, "DFTB3",
                            "Threeob frames containing P or S use s, p and d orbitals on those atoms "
                            "and the published Hubbard derivatives unless explicitly overridden. "
                            "For a mounted P or S lattice register a full NeighborList even at Gamma. "
                            "For CHNO choose threeob for a cluster (default) or lattice Ewald "
                            "(Gamma by default). For ions pass charge in e (positive removes electrons). "
                            "Use multiplicity > 1 and set_spin for open-shell threeob molecules at 0 K. "
                            "For a neutral closed shell pass electronic_temperature [K] to obtain Mermin "
                            "free energy and its forces. Ions, open shells and clusters with an explicit "
                            "temperature use the published Hubbard derivatives. Otherwise call "
                            "set_hubbard_derivatives. "
                            "For a lattice, calc_stress uses the sampling set by set_k_points. "
                            "Both 3ob boundaries use hydrogen damping with exponent 4.0 by default. "
                            "MD, Minimize, MC and Hessian borrow the method via set_evaluator. "
                            "Give NEB one method per image. "
                            "Call set_hydrogen_damping(3.5) or set_hydrogen_damping(None). Pass the "
                            "method to Evaluate.set_evaluator for a driver run.");
    dftb3.def(nb::init<DftbSkSet, int, int>(), nb::arg("sk_set"), nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def(nb::init<DftbSkSet, DftbBoundary, int, int>(), nb::arg("sk_set"), nb::arg("boundary"),
             nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def(nb::init<DftbSkSet, double>(), nb::arg("sk_set"), nb::kw_only(), nb::arg("electronic_temperature"))
        .def(nb::init<DftbSkSet, DftbBoundary, double>(), nb::arg("sk_set"), nb::arg("boundary"), nb::kw_only(),
             nb::arg("electronic_temperature"))
        .def_prop_ro("charge", &DFTB3::charge, "Total molecular charge in e. Positive removes electrons.")
        .def_prop_ro("electronic_temperature", &DFTB3::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("multiplicity", &DFTB3::multiplicity, "Spin multiplicity 2S+1.")
        .def("set_spin", &DFTB3::set_spin, nb::arg("w_ha"), nb::arg("shell_resolved") = false,
             "For open-shell threeob molecules at 0 K, supply spin constants [Ha], e.g. kDftbSpinConstantsPbeHa. "
             "Use the outer-shell diagonal by default or full shell matrices with shell_resolved=True. "
             "Open shells start with k3obHubbardDerivsHa and need a full molecular NeighborList in a driver.")
        .def_prop_ro("shell_resolved_spin", &DFTB3::shell_resolved_spin, "Separate s and p spin populations.")
        .def_prop_ro("spin_w_ha", &DFTB3::spin_w_ha, nb::rv_policy::copy, "Spin constants [Ha].")
        .def("last_mulliken_spin", &DFTB3::last_mulliken_spin, "Atomic alpha minus beta populations [e].")
        .def_prop_ro("sk_set", &DFTB3::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("boundary", &DFTB3::boundary, "Cluster or periodic lattice. MioSketch requires Gamma.")
        .def_prop_ro("neighbor_cutoff", &DFTB3::neighbor_cutoff,
                     "Periodic SCC and D3 cutoff [Å]. Open shells also need a list spanning the molecule.")
        .def("set_k_points", &DFTB3::set_k_points, nb::arg("sampling"),
             "Sample periodic threeob at 0 K with a MonkhorstPack mesh or a KPointList of nonnegative weights.")
        .def_prop_ro("k_points", &DFTB3::k_points, nb::rv_policy::copy, "Configured sampling, Gamma by default.")
        .def("set_third_order", &DFTB3::set_third_order, nb::arg("order"),
             "Select full (default) or diagonal third order for 3ob. Hydrogen damping is independent.")
        .def_prop_ro("third_order", &DFTB3::third_order, "Cubic charge approximation.")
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
            [](const DFTB3& self, nb::object frame_obj, int n_states, int n_occ_window, int n_virt_window) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.td_casida(work, n_states, n_occ_window, n_virt_window);
            },
            nb::arg("frame"), nb::arg("n_states"), nb::arg("n_occ_window") = 0, nb::arg("n_virt_window") = 0,
            "Return the lowest neutral closed-shell threeob singlets [eV] at 0 K with the full SCC charge Hessian. "
            "Uses Frame lengths and preserves the Frame and last results. Windows count frontier orbitals "
            "(0 means all, 512 pairs maximum). A zero or negative squared excitation energy raises RuntimeError.")
        .def("last_e2", &DFTB3::last_e2, "Quadratic SCC energy in the units of last_energy().")
        .def("last_e3", &DFTB3::last_e3, "Cubic SCC energy in the units of last_energy().");
    bind_scc_controls(dftb3);
    bind_entries(dftb3);
    bind_cell_stress(dftb3);
    bind_last_results(dftb3);
    bind_last_scc(dftb3);
    bind_last_thermal(dftb3);
    dftb3
        .def("set_dispersion", &DFTB3::set_dispersion, nb::arg("d3").none(),
             "Add D3(BJ) energy, forces and lattice stress for threeob. Match periodic to the boundary or pass None.")
        .def_prop_ro("dispersion", &DFTB3::dispersion, nb::rv_policy::copy, "DftbD3 parameters or None.");
}
