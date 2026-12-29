/// @file benchmarks/perf/scf/wb97x_cpu.cpp
/// @brief Complete ωB97X moving-grid force call on a chain of waters.
#include "atomiverse/cpu/scf/rks.h"
#include "water_chain.h"

namespace
{
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.wb97x-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "ωB97X analytic forces on a water chain",
                  {"rks-def2svp"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(4);
    if (waters < 1)
        throw UsageError("--size must be positive");
    double energy = 0;
    double residual = 0;
    auto sample = [&] {
        auto frame = water_chain::make(waters);
        RKS mf(BasisSet::Def2SVP, ATV::cpu::xc::XCType::WB97X);
        mf.set_threads(s.threads());
        mf.set_grid(GridLevel::Fine);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_damping(0);
        mf.set_convergence(1e-11, 1e-8);
        mf.set_max_iter(200);
        const auto result = mf.calc_forces(frame);
        energy = mf.energy();
        if (!mf.converged() || !std::isfinite(energy))
            throw std::runtime_error("ωB97X did not converge");
        for (int d = 0; d < 3; ++d)
        {
            double sum = 0;
            for (int i = 0; i < frame.nlocal(); ++i)
                sum += result.forces(i, d);
            if (!std::isfinite(sum))
                throw std::runtime_error("Nonfinite ωB97X force");
            residual = std::max(residual, std::abs(sum));
        }
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("energy", energy, "Ha");
    s.check_invariant("net_force", residual, 1e-6, "eV/Å",
                      "Translation of all atoms and grid parents leaves energy invariant");
}
} // namespace
