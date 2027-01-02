/// @file python/src/bindings/semiempirical/types.cpp
/// @brief Parameter sets, boundaries, solvents and dispersion models that several methods take.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

using namespace ATV;

void bind_semiempirical_types(nb::module_& m)
{
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbOnsiteIntegral;
    using cpu::semiempirical::DftbSkSet;
    using cpu::semiempirical::SlaterKosterSet;
    using cpu::semiempirical::basis_data::DftbSpinConstant;

    using cpu::semiempirical::ALPB;
    nb::class_<ALPB>(m, "ALPB", "Implicit solvent in the equal-volume standard state.")
        .def(nb::init<std::string_view>(), nb::arg("solvent"))
        .def_prop_ro("solvent", &ALPB::solvent);

    using cpu::semiempirical::GBSA;
    nb::class_<GBSA>(m, "GBSA", "Molecular reaction field and solvent-accessible surface.")
        .def(nb::init<std::string_view>(), nb::arg("solvent"),
             "GFN1 selects its own equal-volume fit when set_solvation reads the name. "
             "Fitted GFN2 solvent in the equal-volume standard state.")
        .def_ro("solvent", &GBSA::solvent, "Solvent name for GFN2 or None for DFTB2.")
        .def(nb::init<double, std::map<int, double>, double, double, double>(), nb::arg("dielectric"), nb::arg("radii"),
             nb::arg("surface_tension"), nb::arg("probe_radius") = 1.4, nb::arg("smoothing") = 0.)
        .def_prop_ro(
            "dielectric", [](const GBSA& model) -> double { return model.dielectric; },
            "Relative solvent permittivity.")
        .def_ro("radii", &GBSA::radii, "Intrinsic radii by atomic number [Å].")
        .def_ro("surface_tension", &GBSA::surface_tension, "Surface free energy per area [eV/Å²].")
        .def_ro("smoothing", &GBSA::smoothing, "Surface half-width [Å]. Zero uses exact patches.")
        .def_ro("probe_radius", &GBSA::probe_radius, "Probe radius [Å].");

    bind_energy_result(m);

    using cpu::semiempirical::TdDftbChannel;
    nb::enum_<TdDftbChannel>(m, "TdDftbChannel", "Closed-shell TD-DFTB spin symmetry.")
        .value("singlet", TdDftbChannel::singlet)
        .value("triplet", TdDftbChannel::triplet);

    nb::enum_<DftbBoundary>(m, "DftbBoundary",
                            "Cluster or lattice Hamiltonian — an isolated molecule or a "
                            "supercell. These are DIFFERENT Hamiltonians, not an approximation of "
                            "one another: in SCC methods the lattice second-order term carries the "
                            "Ewald-summed 1/R interaction of every periodic image, which does not "
                            "vanish for a neutral cell because the charge distribution still has "
                            "a dipole. A large empty box is therefore NOT a way to get an "
                            "isolated molecule.")
        .value("cluster", DftbBoundary::cluster,
               "Molecule without a lattice sum. DFTB0 uses one minimum image per pair in a periodic box.")
        .value("lattice", DftbBoundary::lattice,
               "3-D lattice: image-summed H0/S/repulsive and, for SCC only, an Ewald-summed "
               "charge kernel.");

    nb::class_<SlaterKosterSet>(m, "SlaterKosterSet",
                                "Read simple H/C/N/O SKF grids and spline repulsion once. Include both directions.")
        .def(nb::init<const std::filesystem::path&>(), nb::arg("directory"));
    nb::enum_<DftbSkSet>(m, "DftbSkSet",
                         "Which static Slater-Koster parameter set DFTB0 / DFTB2 / "
                         "DFTB3 uses. Both mio and 3ob are transcribed into "
                         "the library; there is no runtime .skf reader. "
                         "Hubbard U^d and collinear W are NOT part of the "
                         "SK set; give them through DFTB2.set_spin and "
                         "DFTB3.set_hubbard_derivatives.")
        .value("mio", DftbSkSet::MioSketch,
               "DFTB.org mio-1-1 H/C/N/O — onsite energies, Hubbard U, the "
               "two-centre grids and the spline repulsive.")
        .value("threeob", DftbSkSet::ThreeOb,
               "DFTB.org 3ob-3-1 organic CHNO. DFTB0 accepts closed-shell molecules and ions, "
               "and neutral insulating lattices at 0 K. "
               "DFTB3 also includes phosphorus and sulfur with d orbitals. "
               "DFTB2 accepts molecular open shells with set_spin at zero and positive temperatures. "
               "For neutral closed-shell DFTB2 lattices, set_k_points selects a mesh beyond Gamma.");

    nb::class_<DftbOnsiteIntegral>(
        m, "DftbOnsiteIntegral",
        "Symmetric on-site shell matrices [Hartree], flattened ss, sp, ps, pp or just ss for H.")
        .def(nb::init<int, std::vector<double>, std::vector<double>>(), nb::arg("z"), nb::arg("uu_ha"),
             nb::arg("ud_ha"))
        .def_ro("z", &DftbOnsiteIntegral::z, "Atomic number.")
        .def_ro("uu_ha", &DftbOnsiteIntegral::uu_ha, "Parallel-spin integrals [Hartree].")
        .def_ro("ud_ha", &DftbOnsiteIntegral::ud_ha, "Opposite-spin integrals [Hartree].");

    nb::class_<DftbSpinConstant>(m, "DftbSpinConstant",
                                 "One element's shell-resolved collinear spin constants W^A_ll' "
                                 "[Hartree], in the order (w_ss, w_sp, w_ps, w_pp). Give a table of "
                                 "these to DFTB2.set_spin or DFTB3.set_spin. The published PBE set is "
                                 "kDftbSpinConstantsPbeHa.")
        .def(
            "__init__",
            [](DftbSpinConstant* self, int z, int n_shell, const std::array<std::array<double, 2>, 2>& w_ha) {
                new (self) DftbSpinConstant{z, n_shell, {{w_ha[0][0], w_ha[0][1]}, {w_ha[1][0], w_ha[1][1]}}};
            },
            nb::arg("z"), nb::arg("n_shell"), nb::arg("w_ha"))
        .def_ro("z", &DftbSpinConstant::z, "Atomic number Z (dimensionless).")
        .def_ro("n_shell", &DftbSpinConstant::n_shell, "Valence shells: 1 (s only) or 2 (s+p).")
        .def_prop_ro(
            "w_ha",
            [](const DftbSpinConstant& s) {
                return std::array<std::array<double, 2>, 2>{{std::array<double, 2>{s.w_ha[0][0], s.w_ha[0][1]},
                                                             std::array<double, 2>{s.w_ha[1][0], s.w_ha[1][1]}}};
            },
            "Shell-resolved W_ll' [Ha]; row-major [[ss, sp], [ps, pp]].");

    m.attr("kDftbSpinConstantsPbeHa") = nb::cast(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);
    m.attr("kDftbSpinConstantsLdaHa") = nb::cast(cpu::semiempirical::basis_data::kDftbSpinConstantsLdaHa);

    bind_monkhorst_pack(m);
    bind_k_point_list(m);

    using cpu::semiempirical::DftbD4;
    nb::class_<DftbD4>(m, "DftbD4",
                       "Molecular D4(BJ) with EEQ2019 charges summing to DFTB2.charge. "
                       "Use method.set_dispersion(DftbD4(...)) to replace D3. "
                       "Omitted coefficients use the mio or 3ob fit for the selected terms.")
        .def(nb::init<bool, double, std::optional<double>, std::optional<double>, std::optional<double>>(),
             nb::arg("three_body") = false, nb::arg("s6") = 1., nb::arg("s8").none() = nb::none(),
             nb::arg("a1").none() = nb::none(), nb::arg("a2").none() = nb::none())
        .def_ro("three_body", &DftbD4::three_body, "Include neutral ATM triples (s9=1).")
        .def_ro("s6", &DftbD4::s6, "C6 scale (dimensionless).")
        .def_ro("s8", &DftbD4::s8, "C8 scale (dimensionless).")
        .def_ro("a1", &DftbD4::a1, "BJ radius scale (dimensionless).")
        .def_ro("a2", &DftbD4::a2, "BJ radius offset [Bohr].");

    using cpu::semiempirical::DftbD3;
    nb::class_<DftbD3>(m, "DftbD3",
                       "D3(BJ) dispersion for DFTB2 and DFTB3. The defaults are the published "
                       "DFTB3-D3(BJ) damping for an isolated cluster.")
        .def(
            "__init__",
            [](DftbD3* self, bool periodic, bool three_body, double cutoff, double s6, double s8, double a1,
               double a2) { new (self) DftbD3{periodic, three_body, cutoff, s6, s8, a1, a2}; },
            nb::arg("periodic") = DftbD3{}.periodic, nb::arg("three_body") = DftbD3{}.three_body,
            nb::arg("cutoff") = DftbD3{}.cutoff, nb::arg("s6") = DftbD3{}.s6, nb::arg("s8") = DftbD3{}.s8,
            nb::arg("a1") = DftbD3{}.a1, nb::arg("a2") = DftbD3{}.a2)
        .def_ro("periodic", &DftbD3::periodic,
                "Sum all images within the cutoff in a fully periodic cell, including triclinic cells.")
        .def_ro("three_body", &DftbD3::three_body, "Include Axilrod-Teller-Muto triples (s9=1).")
        .def_ro("cutoff", &DftbD3::cutoff, "Pair cutoff [Å]. CN and ATM edges are capped at 40 Bohr.")
        .def_ro("s6", &DftbD3::s6, "C6 scale (dimensionless).")
        .def_ro("s8", &DftbD3::s8, "C8 scale (dimensionless).")
        .def_ro("a1", &DftbD3::a1, "BJ radius scale (dimensionless).")
        .def_ro("a2", &DftbD3::a2, "BJ radius offset [Bohr].");
}
