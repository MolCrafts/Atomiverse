#include "../core/timer.h"
#include "../pw/si_supercell.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/phonon.h"

#include <cmath>
#include <memory>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case vibration.phonon-pw-cpu --threads 1 --warmup 0 --repeats 1
// AMD EPYC 9655, 1 thread, one warm-up round then best of five alternating sweeps:
// Si4 native 12.164 s, Python Phonon.run 10.276 s, Quantum ESPRESSO 7.6 pw.x
// plus centered differences and diagonalization 74.824 s. Diagnostic times only:
// PW density tolerance 1e-12, reference energy threshold 1e-16 Ry for converged forces.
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
