/// Fresh UHF through four right ionizations of an aligned (H2O)n+ chain.
/// atv_perf run --case scf.ueom-ip-ccsd-cpu --size 5 --threads 1 --warmup 0 --repeats 1
/// PySCF 2.15.1 UHF, UCCSD and EOMIP with the same MO integrals reused.
/// Rescale the DIIS vectors by 1e5 before extrapolation and undo it afterward
/// to keep the absolute dependence cutoff below the 1e-10 increment threshold.
/// Best of five alternating samples after one warm-up, AMD EPYC 9655, 15 atoms, one thread.
/// Native 25.9641 s, public Python 25.9849 s, PySCF 4.08704 s.
#include "atomiverse/cpu/scf/uhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.ueom-ip-ccsd-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "UHF and four EOM-IP-CCSD roots of (H2O)n+ in STO-3G",
                  {"cold"}})
{
    const int waters = s.size(5);
    if (waters < 1 || waters > 10)
        throw UsageError("choose 1 to 10 waters for the in-core calculation");
    const auto prototype = water_chain::aligned(waters);
    EOMIPCCSDResult result;
    const auto sample = [&] {
        auto frame = prototype;
        UHF mf(BasisSet::STO3G, 5 * waters, 5 * waters - 1, 1, 1e-11, 200);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-8);
        mf.set_damping(0.);
        mf.set_diis(8, 1);
        CCSD<UHF> method(mf);
        method.set_max_iter(200);
        method.set_convergence(1e-10);
        method.set_diis(8);
        result = method.eom_ip_ccsd(frame, 4);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    const auto& e = result.energy_ev;
    const auto& residual = result.residual_norm_ha;
    const bool valid = result.converged && e.size() == 4 && std::ranges::is_sorted(e) &&
                       std::ranges::all_of(e, [](double x) { return std::isfinite(x); }) && residual.size() == 4 &&
                       std::ranges::all_of(residual, [](double x) { return x >= 0 && x < 1e-9; });
    s.check_invariant("spectrum", valid ? 0. : 1., 0., "1",
                      "Four ordered roots with normalized residuals below 1e-9 Ha");
    s.metric("first_ip", e.at(0), "eV");
    if (waters == 5)
    {
        constexpr double roots[] = {8.830492624597817, 8.830492624654415, 9.423793153478936, 9.423793153486454};
        for (int k = 0; k < 4; ++k)
            s.check_oracle("ip_" + std::to_string(k + 1), e.at(k), roots[k], 1e-5, 0., "eV", "PySCF 2.15.1, (H2O)5+");
    }
}
} // namespace
