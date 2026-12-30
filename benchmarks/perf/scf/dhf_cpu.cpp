// atv_perf run --case scf.dhf-cpu --size 8 --threads 1. Eight HCl (16 atoms), 6-31G.
// AMD EPYC 9655, one active thread each. Best of five alternating calls after warmup, core guess included.
// Public Python calc_energy 13.6460 s, PySCF 2.15.1 DHF.scf(dm0=init_guess_by_1e()) 111.509 s.
// Native best of five 14.7526 s. Full overlap metric (1e-9), SSLL, no SSSS correction or relaxed check.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/scf/dhf.h"
#include <cmath>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.dhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Dirac–Coulomb energy of a 6-31G HCl chain with Gaussian nuclei",
                  {"hcl-chain"},
                  0.03,
                  1e-4})
{
    const int count = s.size(8);
    if (count < 1)
        throw UsageError("--size must be positive");
    double energy = 0.;
    auto solve = [&] {
        ATV::cpu::Frame frame(2 * count);
        for (int i = 0; i < 2 * count; ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = i % 2 ? 1 : 17;
            const int molecule = i / 2;
            frame.span(ATV::kAtom_x)[i] = 4. * molecule;
            frame.span(ATV::kAtom_y)[i] = 0.;
            frame.span(ATV::kAtom_z)[i] = i % 2 ? 1.2746 : 0.;
        }
        ATV::cpu::scf::DHF method{
            ATV::cpu::scf::BasisSet::Pople631G, 0, 1e-11, 200, {{17, 4e8}, {1, 2e9}}, 1e-8, false};
        energy = method.calc_energy(frame).energy_ha;
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", 2 * count, "count");
    s.metric("energy", energy, "Ha");
    if (!std::isfinite(energy))
        throw std::runtime_error("Nonfinite DHF total energy");
    if (count == 8)
    {
        s.check_oracle("energy", energy, -3691.7021123929953, 1e-7, 0., "Ha",
                       "PySCF 2.15.1 SSLL, no SSSS correction, full metric at 1e-9, core guess");
    }
}
} // namespace
