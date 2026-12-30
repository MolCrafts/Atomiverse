/// atv_perf run --case pw.berry-cpu --size 2 --threads 1
/// Polar 3C-SiC, 8 atoms per layer, PBE, GTH-PBE-q4, 25/100 Ry, Gamma SCF.
/// QE 7.6 pw.x SCF + lberry NSCF, gdir=3, nppstr=9, four strings, one empty band.
/// conv_thr=1e-10, NSCF CG with diago_thr_init=1e-12 and diago_cg_maxiter=200.
/// AMD EPYC 9655, Si8C8, one thread, best of five alternating runs after warm-up.
/// Native 17.6273 s, Python BerryPolarization.compute 16.9859 s, Quantum ESPRESSO 66.6895 s.
#include "../core/perf.h"
#include "atomiverse/cpu/electronic/berry_phase.h"
#include "atomiverse/cpu/planewave/berry_polarization.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw.h"
#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s,
              {"pw.berry-cpu", Backend::cpu, Scope::warm_e2e, "Polar SiC, Berry polarization including SCF", {"pbe"}})
{
    const int layers = s.size(2);
    if (layers < 1 || layers > 2)
        throw UsageError("--size must be 1 or 2 conventional SiC cells along z");

    // Zinc blende, with the first carbon displaced by 0.01 a along the strings.
    constexpr double a = 4.36; // Å
    constexpr double sites[][3] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};
    cpu::Frame frame(8 * layers);
    auto cell = Mat3::cubic(a);
    cell(2, 2) = a * layers;
    frame.box.set_cell(cell);
    for (int i = 0; i < 8 * layers; ++i)
    {
        const int layer = i / 8;
        const bool carbon = i % 8 >= 4;
        const double offset = carbon ? 0.25 : 0;
        const auto& site = sites[i % 4];
        frame.span(kAtom_atomic_number)[i] = carbon ? 6 : 14;
        frame.span(kAtom_mass)[i] = carbon ? 12.011 : 28.0855;
        frame.span(kAtom_x)[i] = a * (site[0] + offset);
        frame.span(kAtom_y)[i] = a * (site[1] + offset);
        frame.span(kAtom_z)[i] = a * (site[2] + offset + layer + (i == 4 ? 0.01 : 0));
    }

    using cpu::pw::GthPseudopotential;
    cpu::pw::PW method{{std::make_shared<GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4"),
                        std::make_shared<GthPseudopotential>(molrs::Element::C, "GTH-PBE-q4")},
                       25,
                       cpu::xc::XCType::PBE};
    method.set_k_points({{1, 1, 1}, true, false});
    method.set_grid({32, 32, 32 * layers});
    method.set_mixing(0.3);
    method.set_max_iter(100);
    method.set_convergence(1e-6);
    cpu::pw::BerryPolarization berry;
    berry.set_directions({false, false, true});
    berry.set_strings(2, 8);
    cpu::pw::BerryPolarizationResult result;
    const auto sample = [&] {
        result = berry.compute(method, frame);
        if (!result.scf_converged || !std::isfinite(result.energy_ry))
            throw std::runtime_error("Berry polarization SCF failed to converge");
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", result.energy_ry, "Ry");
    const double reference = layers == 1 ? -0.02495 : -0.01298;
    const double delta = cpu::electronic::wrap_centered(result.p_frac[2] - reference, 2.0);
    s.check_oracle("polarization", reference + delta, reference, 1e-4, 0, "e",
                   "Quantum ESPRESSO 7.6 pw.x TOTAL PHASE along axis 3 modulo 2 e");
}
} // namespace
