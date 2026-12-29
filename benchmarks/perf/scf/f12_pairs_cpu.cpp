/// @brief Both occupied operators on a retained spherical def2-SVP water chain.
// atv_perf run --case scf.f12-pairs-cpu --variant occupied --size 6 --threads 1
// Six waters, 144 spherical AOs, 30 occupied, zeta=1/Bohr. AMD EPYC 9655, best of five alternating
// samples on one thread, RHF excluded. Native 5.97146 s, Python F12Pairs.run 5.38491 s,
// PySCF 2.15.1 int2e_stg and int2e_yp (s1) with mp2f12_slow.trans 58.6457 s.
// For the energy check only, replace inter-oxygen (1s s|1s s) with the normalized Gaussian
// convolution in the MP2 guide. The reference plateaus for distant tight primitives.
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
    const int waters = s.size(6);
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
