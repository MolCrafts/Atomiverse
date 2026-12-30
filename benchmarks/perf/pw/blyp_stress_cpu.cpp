/// @file benchmarks/perf/pw/blyp_stress_cpu.cpp
/// @brief BLYP Gaussian stress of sheared diamond silicon, including setup.
/// atv_perf run --case pw.blyp-occupation-stress-cpu --size 2 --threads 1
/// 64 Si, 160 bands, 50^3 grid, 12/48 Ry, Gaussian width 0.02 Ry, tolerance 1e-8.
/// AMD EPYC 9655, one thread on the same core, best of five alternating fresh calls after warm-up.
/// atv_perf 7.544 s, Python PW.calc_stress 7.579 s, Quantum ESPRESSO 7.6 pw.x -in pin.in 7.648 s.
#include "si_supercell.h"

#include <algorithm>
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"pw.blyp-occupation-stress-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "BLYP Gamma stress on sheared diamond Si with Gaussian occupations",
                  {"gaussian"},
                  0.03,
                  1e-3})
{
    const int n = pw_si::size_of(s);
    auto frame = pw_si::make_si_supercell(n);
    constexpr double shear = 0.05;
    auto cell = frame.box.cell();
    cell(0, 1) = shear * cell(1, 1);
    frame.box.set_cell(cell);
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kAtom_x)[i] += shear * frame.span(kAtom_y)[i];
    frame.span(kAtom_x)[0] += 0.08;

    const int grid = 24 * n + 2;
    const double tol = s.param_number("tol", 1e-8);
    double xy = 0;
    double electrons = 0;
    auto sample = [&] {
        cpu::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4")},
                       12.,
                       cpu::xc::XCType::BLYP};
        pw.set_grid({grid, grid, grid});
        pw.set_smearing(electronic::Smearing::gaussian, 0.02);
        pw.set_extra_bands(frame.nlocal() / 2);
        pw.set_mixing(0.35);
        pw.set_convergence(tol);
        pw.set_max_iter(250);
        const auto stress = pw.calc_stress(frame);
        pw_si::require(pw.last_result(), "BLYP");
        if (!std::ranges::all_of(stress, [](double value) { return std::isfinite(value); }))
            throw std::runtime_error("Nonfinite BLYP stress");
        xy = stress[3];
        electrons = pw.last_result().n_elec_occ;
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("stress_xy", xy, "eV/A^3");
    s.check_invariant("population", electrons - 4 * frame.nlocal(), 1e-8, "electrons", "Four valence electrons per Si");
}
} // namespace
