// atv_perf run --case scf.dhf-cpu --size 8 --threads 1. Eight HCl (16 atoms), 6-31G.
// AMD EPYC 9655, one active thread each. Best of five alternating calls after warmup, core guess included.
// Public Python calc_energy 13.6460 s, PySCF 2.15.1 DHF.scf(dm0=init_guess_by_1e()) 111.509 s.
// Native best of five 14.7526 s. Full overlap metric (1e-9), SSLL, no SSSS correction or relaxed check.
//
// atv_perf run --case scf.dhf-cpu --variant hf-gaunt --size 23 --threads 1 --warmup 1 --repeats 1
// 23 HF (46 atoms), STO-3G, point nuclei, SSLL + Gaunt, core guess, tol 1e-11 and residual 1e-8 Ha.
// AMD EPYC 9655, one active thread each. Alternate each command with PySCF 2.15.1 DHF.scf(dm0=init_guess_by_1e()).
// Best of five warm pairs at load 93–209 was 9.54878 s native and 97.7964 s PySCF.
// A separate five-pair run at load 114–182 gave 11.4241 s for public Python calc_energy and 97.5602 s for PySCF.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/dhf.h"
#include <cmath>
#include <map>
#include <utility>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.dhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Four-component energy of an HCl chain or an HF chain with Gaunt interaction",
                  {"hcl-chain", "hf-gaunt"},
                  0.03,
                  1e-4})
{
    const bool gaunt = s.variant() == "hf-gaunt";
    const int count = s.size(gaunt ? 23 : 8);
    constexpr double bohr = ATV::units::kBohrInAngstrom;
    const double spacing = gaunt ? 7.5 * bohr : 4.;
    const double bond = gaunt ? 1.73 * bohr : 1.2746;
    const int halogen = gaunt ? 9 : 17;
    if (count < 1)
        throw UsageError("--size must be positive");
    double energy = 0.;
    auto solve = [&] {
        ATV::cpu::Frame frame(2 * count);
        for (int i = 0; i < 2 * count; ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = i % 2 ? 1 : halogen;
            const int molecule = i / 2;
            frame.span(ATV::kAtom_x)[i] = spacing * molecule;
            frame.span(ATV::kAtom_y)[i] = 0.;
            frame.span(ATV::kAtom_z)[i] = i % 2 ? bond : 0.;
        }
        using namespace ATV::cpu::scf;
        std::map<int, double> exponents;
        if (!gaunt)
            exponents = {{17, 4e8}, {1, 2e9}};
        DHF method{gaunt ? BasisSet::STO3G : BasisSet::Pople631G, 0, 1e-11, 200, std::move(exponents), 1e-8};
        method.set_gaunt(gaunt);
        energy = method.calc_energy(frame).energy_ha;
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", 2 * count, "count");
    s.metric("energy", energy, "Ha");
    if (!std::isfinite(energy))
        throw std::runtime_error("Nonfinite DHF total energy");
    if (gaunt && count == 23)
    {
        s.check_oracle("energy", energy, -2268.4617901874904, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 STO-3G, point nuclei, SSLL + Gaunt, no SSSS correction, core guess");
    }
    if (!gaunt && count == 8)
    {
        s.check_oracle("energy", energy, -3691.7021123929953, 1e-7, 0., "Ha",
                       "PySCF 2.15.1 SSLL, no SSSS correction, full metric at 1e-9, core guess");
    }
}
} // namespace
