/// @brief Fresh UHF, spectral G0W0 and three neutral roots of H_N+.
/// atv_perf run --case scf.ubse-cpu --variant full --size 32 --threads 1
/// Public Python calls, AMD EPYC 9655, one thread, H32+ (511 singles), one warm sample:
/// UHF.calc_energy + UBSE.solve(3) 0.233 s, PySCF 2.15.1 UHF + UGWExactDF + BSE.kernel('u') 0.460 s.
/// Both use MINAO, 1e-11 UHF thresholds, def2-universal-jkfit, eta=0.005 Ha and 1e-9 Ha residuals.
#include "atomiverse/cpu/scf/bse.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "uhf_tda.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(
    s, {"scf.ubse-cpu", Backend::cpu, Scope::warm_e2e, "UHF + spectral G0W0 + BSE on H_N+ / STO-3G", {"full", "tda"}})
{
    const int n = s.size(32);
    if (n < 4 || n % 2 != 0)
        throw UsageError("--size must be even and at least 4");
    const auto prototype = uhf_tda::hydrogen_chain(n);
    const bool tda = s.variant() == "tda";
    UBSEResult result;
    auto sample = [&] {
        auto frame = prototype;
        UHF mf(BasisSet::STO3G, n / 2, n / 2 - 1, 1, 1e-11, 300);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-11);
        mf.calc_energy(frame);
        result = BSE<UHF>{mf}.solve(3, tda);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    const auto& e = result.energy_ev;
    const bool valid = e.size() == 3 && e.front() > 0. && std::ranges::is_sorted(e) &&
                       std::ranges::all_of(e, [](double x) { return std::isfinite(x); });
    s.check_invariant("positive_spectrum", valid ? 0. : 1., 0., "1", "Three ordered positive finite roots");
    s.metric("singles", 0.5 * n * n - 1, "count");
    s.metric("first_root", e.at(0), "eV");
}
} // namespace
