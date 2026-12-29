/// @brief Complete RHF and fixed-domain CCSD on an asymmetric water chain.
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.local-cc-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "fresh RHF and projected CCSD on STO-3G water chains",
                  {"cold"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(3);
    if (waters < 1)
        throw UsageError("--size must be positive");
    auto frame = water_chain::make(waters);
    // Lift the near-degeneracies of the regular chain before pair selection.
    for (int i = 0; i < 3 * waters; ++i)
    {
        const double k = static_cast<double>(i / 3);
        frame.span(ATV::kAtom_x)[i] = 3.12 * k + 0.037 * k * k;
        frame.span(ATV::kAtom_y)[i] += 0.23 * k;
        frame.span(ATV::kAtom_z)[i] += 0.11 * k * k;
    }
    CCSDResult result{};
    auto run = [&] {
        RHF hf{BasisSet::STO3G, 0, 1e-12, 200};
        hf.set_convergence(1e-12, 1e-10);
        hf.set_diis(8, 1);
        hf.set_init_guess(InitGuess::Hcore);
        hf.set_damping(0);
        CCSD<RHF> cc{hf};
        cc.set_pno_threshold(1e-5);
        result = cc.calc_energy(frame);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (!result.converged || !std::isfinite(result.e_tot))
        throw std::runtime_error("invalid projected CCSD energy");
    s.metric("nao", 7 * waters, "count");
    s.metric("cc_iterations", result.iterations, "count");
    if (waters == 3)
    {
        s.check_oracle("e_tot", result.e_tot, -225.0318462132869, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 projected RCCSD, STO-3G water trimer, cutoff 1e-5");
    }
    else if (waters == 4)
    {
        s.check_oracle("e_tot", result.e_tot, -300.04019680069166, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 projected RCCSD, STO-3G water tetramer, cutoff 1e-5");
    }
}
} // namespace
