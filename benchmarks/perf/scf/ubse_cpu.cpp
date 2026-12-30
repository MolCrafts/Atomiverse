/// @brief Fresh UHF, spectral G0W0 and three neutral roots of H_N+.
/// atv_perf run --case scf.ubse-cpu --variant full --size 32 --threads 1
/// Compare with PySCF 2.15.1 UHF + UGWExactDF + BSE.kernel('u') on H32+ (511 singles).
/// MINAO, 1e-11 UHF thresholds, def2-universal-jkfit, eta=0.005 Ha and 1e-9 Ha residuals.
#include <array>
#include <string>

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
    if (!tda && n == 32)
    {
        // PySCF 2.15.1, full response with residue_thresh=1e-18, energies in eV.
        constexpr std::array roots{2.7106726621876094, 2.773350168362602, 2.806216572092093};
        for (std::size_t i = 0; i < roots.size(); ++i)
            s.check_oracle("root_" + std::to_string(i + 1), e.at(i), roots[i], 1e-5, 0., "eV", "PySCF 2.15.1, H32+");
    }
}
} // namespace
