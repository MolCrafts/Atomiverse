#include "../core/timer.h"
#include "../pw/si_supercell.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/phonon.h"

#include <cmath>
#include <memory>
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case vibration.phonon-pw-cpu --threads 1 --warmup 1 --repeats 5 --json si4.json
// To alternate, use --warmup 0 --repeats 1 for six pairs. Discard the first
// pair and concatenate the other five native sample arrays for suite.py add.
// Quantum ESPRESSO 7.6 pw.x, one rank and thread, from scratch, PZ, nosym/noinv,
// Davidson, mixing_beta=0.5, conv_thr=1e-16 Ry. Include all 24 pw.x launches,
// centered XML force differences, symmetrization and diagonalization.
// Diamond Si, double the first primitive vector. Each of the 24 displacements
// solves eight doubly occupied bands at Gamma, 20/80 Ry and 64 x 32 x 32.
ATV_PERF_CASE(s, {"vibration.phonon-pw-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diamond Si plane-wave finite displacements and supercell modes",
                  {"si4"}})
{
    constexpr double edge = pw_si::kA;
    cpu::Frame unit(2);
    Mat3 lattice{};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            lattice(i, j) = i == j ? 0 : edge / 2;
    }
    unit.box.set_cell(lattice);
    for (int i = 0; i < 2; ++i)
    {
        unit.span(kAtom_tag)[i] = i + 1;
        unit.span(kAtom_atomic_number)[i] = 14;
        unit.span(kAtom_mass)[i] = 28.085;
        unit.span(kAtom_x)[i] = i * edge / 4;
        unit.span(kAtom_y)[i] = i * edge / 4;
        unit.span(kAtom_z)[i] = i * edge / 4;
    }
    auto si = std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_lda_nc.upf"));
    cpu::pw::PW method{{si}, 20., cpu::xc::XCType::PZ81};
    method.set_grid({64, 32, 32});
    method.set_mixing(0.5);
    method.set_max_iter(200);
    method.set_convergence(1e-12);
    cpu::vib::Phonon driver(2, 1, 1);
    driver.set_evaluator_ref(method);
    driver.set_threads(s.threads());
    driver.build();
    s.metric("atoms", 4, "count");
    Timer timer(s, driver, unit, 1);
    timer.warmup();
    timer.measure();
    // Bound the SCF Coulomb residual in Ry for every converged displacement.
    // 4 pi V sum_{G != 0} |delta rho(G)|^2 / G^2 <= V L^2 ||delta rho||^2 / pi,
    // since |G| >= 2 pi / L for the longest cell vector L. Here V=a^3/2, L^2=2a^2.
    const double a = edge * units::kAngstromInBohr;
    const double residual_bound = std::pow(a, 5) * method.tol() * method.tol() / std::numbers::pi;
    s.check_invariant("scf_coulomb_residual_bound", residual_bound, 1e-16, "Ry",
                      "Density tolerance must ensure the same SCF accuracy as conv_thr");
    const auto& result = driver.last_result();
    s.check_invariant("mode_count_error", static_cast<double>(result.frequencies.size()) - 12, 0, "count",
                      "Three modes per Si atom");
    // The force error of 1e-6 eV/Angstrom gives a 1e-3 eV/Angstrom^2 entry
    // bound and hence a spectral error <= 12e-3 / 28.085.
    const double highest = result.frequencies.at(11);
    const double scale = std::sqrt(cpu::vib::nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2) * cpu::vib::nist::au2wavenumber();
    s.check_oracle("largest_eigenvalue", highest * std::abs(highest) / (scale * scale), 1.7855737314076845,
                   12e-3 / 28.085, 0, "eV/(Angstrom^2 amu)",
                   "Quantum ESPRESSO 7.6 PZ81 Si_lda_nc.upf, centered XML forces at +/-0.001 Angstrom, 1e-16 Ry");
}
} // namespace
