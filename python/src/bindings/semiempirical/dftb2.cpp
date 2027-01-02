/// @file python/src/bindings/semiempirical/dftb2.cpp
/// @brief DFTB2 construction and registration.
#include "dftb2/methods.h"
#include "dftb2/response.h"
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/dftb2.h"

using namespace ATV;

void bind_dftb2(nb::module_& m)
{
    using cpu::semiempirical::DFTB2;
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbSkSet;
    using cpu::semiempirical::SlaterKosterSet;

    bind_td_dftb_types(m);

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
        .def_prop_ro("electronic_temperature", &DFTB2::electronic_temperature, "Electronic temperature [K].");

    bind_dftb2_methods(dftb2);
    bind_scc_controls(dftb2);
    bind_cell_stress(dftb2);
    bind_entries(dftb2);
    bind_last_results(dftb2);
    bind_last_scc(dftb2);
    bind_last_thermal(dftb2);
}
