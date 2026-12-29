/// @brief Both occupied operators on a retained spherical def2-SVP water chain.
#include "atomiverse/cpu/scf/f12.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.f12-pairs-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Occupied Slater and Yukawa integrals, def2-SVP water chain (RHF excluded)",
                  {"occupied"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(4);
    if (waters < 1)
        throw UsageError("--size must be positive");
    auto frame = water_chain::make(waters);
    RHF hf{BasisSet::Def2SVP, 0, 1e-12, water_chain::kMaxIterations};
    hf.set_diis(8, 1);
    hf.set_init_guess(InitGuess::Hcore);
    hf.set_convergence(1e-12, 1e-10);
    hf.calc_energy(frame);
    const F12Pairs pairs(hf, 1.);
    F12PairResult last;
    auto run = [&] { last = pairs.run(); };
    s.warmup(run);
    s.measure(1, "call", run);
    const int occupied = 5 * waters;
    double trace = 0.;
    for (int i = 0; i < occupied; ++i)
    {
        for (int j = 0; j < occupied; ++j)
        {
            const double r = last.slater(i, i, j, j);
            const double y = last.yukawa(i, i, j, j);
            if (!(r >= 0. && r <= 1. && y >= 0. && std::isfinite(y)))
                throw std::runtime_error("invalid direct pair integral");
            trace += y;
        }
    }
    s.metric("occupied", occupied, "count");
    s.metric("nao", 24 * waters, "count");
    s.metric("yukawa_trace", trace, "Ha");
    s.check_invariant("exchange", std::abs(last.slater(0, 1, 1, 0) - last.slater(1, 0, 1, 0)), 1e-12, "1",
                      "pair symmetry");
}
} // namespace
