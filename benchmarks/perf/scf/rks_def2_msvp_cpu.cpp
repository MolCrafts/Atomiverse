/// @file benchmarks/perf/scf/rks_def2_msvp_cpu.cpp
/// @brief PBE/def2-mSVP on a chain of parallel waters 4 Å apart.
#include "atomiverse/cpu/scf/rks.h"
#include "water_chain.h"
#include <cmath>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.rks-def2-msvp-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PBE/def2-mSVP water chain, fresh RKS per call",
                  {"cold"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(32);
    if (waters < 1)
        throw UsageError("--size must be positive");
    auto frame = water_chain::make(waters);
    auto call = [&] {
        RKS method{BasisSet::Def2MSVP, cpu::xc::XCType::PBE};
        method.set_init_guess(InitGuess::Hcore);
        method.set_max_iter(200);
        method.set_convergence(1e-11, 1e-8);
        if (s.threads() > 0)
            method.set_threads(s.threads());
        method.calc_energy(frame);
        if (!method.converged() || !std::isfinite(method.energy()))
            throw std::runtime_error("PBE/def2-mSVP did not converge");
        return method.energy();
    };
    s.warmup(call);
    double energy = 0;
    s.measure(1, "call", [&] { energy = call(); });
    s.metric("energy", energy, "Ha");
    if (waters == 1)
    {
        s.check_oracle("energy", energy, -76.3137755729656, 1e-8, 0, "Ha",
                       "PySCF 2.15.1 PBE/def2-mSVP, level 3, water chain monomer, Hcore guess");
    }
    if (waters == 32)
    {
        s.check_oracle("energy", energy, -2441.981330033552, 1e-8, 0, "Ha",
                       "PySCF 2.15.1 PBE/def2-mSVP, level 3, 32 waters 4 Å apart, Hcore guess");
    }
}
} // namespace
