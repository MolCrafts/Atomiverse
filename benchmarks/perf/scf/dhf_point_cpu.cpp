// atv_perf run --case scf.dhf-point-cpu --size 10 --threads 1 --warmup 1 --repeats 1
// Ten HF molecules (20 atoms, 110 spatial AOs), 6-31G. AMD EPYC 9655, one active thread each.
// Best of five alternating calls including core guess. Native 10.1792 s, Python calc_energy 9.5250 s.
// PySCF 2.15.1 DHF.kernel(dm0=init_guess_by_1e()) 68.3645 s. Full metric, direct_scf_tol=1e-15,
// conv_check=False, energy and gradient thresholds 1e-11 and 1e-8 Ha.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/dhf.h"
#include <cmath>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.dhf-point-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Dirac–Coulomb energy of a 6-31G HF chain with point nuclei",
                  {"hf-chain"},
                  0.03,
                  1e-4})
{
    const int count = s.size(10);
    if (count < 1)
        throw UsageError("--size must be positive");
    double energy = 0.;
    auto solve = [&] {
        ATV::cpu::Frame frame(2 * count);
        for (int i = 0; i < 2 * count; ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = i % 2 ? 1 : 9;
            const int molecule = i / 2;
            frame.span(ATV::kAtom_x)[i] = 7.5 * molecule * ATV::units::kBohrInAngstrom;
            frame.span(ATV::kAtom_y)[i] = 0.;
            frame.span(ATV::kAtom_z)[i] = i % 2 ? 1.73 * ATV::units::kBohrInAngstrom : 0.;
        }
        ATV::cpu::scf::DHF method{ATV::cpu::scf::BasisSet::Pople631G, 0, 1e-11, 200, {}, 1e-8};
        energy = method.calc_energy(frame).energy_ha;
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", 2 * count, "count");
    s.metric("energy", energy, "Ha");
    if (!std::isfinite(energy))
        throw std::runtime_error("Nonfinite DHF total energy");
    if (count == 10)
    {
        s.check_oracle("energy", energy, -1000.721272551297, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 full Dirac–Coulomb, full metric at 1e-9, core guess");
    }
}
} // namespace
