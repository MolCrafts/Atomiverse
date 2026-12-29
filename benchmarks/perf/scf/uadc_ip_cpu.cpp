/// @brief Fresh UHF followed by five IP-ADC(3) roots of H_N+ in STO-3G.
/// atv_perf run --case scf.uadc3-ip-cpu --size 80 --threads 1 --repeats 5
/// PySCF 2.15.1, MINAO UHF, 1e-11 thresholds, exact IP-ADC(3), 1e-9 Ha residuals.
/// AMD EPYC 9655, one thread, best of five alternating H80+ calls.
/// Native 18.3493 s vs PySCF 39.5551 s. Public Python 18.6254 s vs PySCF 44.0362 s.
#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "uhf_tda.h"
#include <array>
#include <string>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s,
              {"scf.uadc3-ip-cpu", Backend::cpu, Scope::warm_e2e, "UHF and five IP-ADC(3) roots on H_N+ / STO-3G", {}})
{
    const int n = s.size(80);
    if (n < 4 || n % 2 != 0)
    {
        throw UsageError("--size must be even and at least 4");
    }
    const auto prototype = uhf_tda::hydrogen_chain(n);
    UIPADC3Result result;
    auto sample = [&] {
        auto frame = prototype;
        UHF mf(BasisSet::STO3G, n / 2, n / 2 - 1, 1, 1e-11, 300);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-11);
        mf.calc_energy(frame);
        result = ADC<UHF>{mf}.ip_adc3(5);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    const auto& energies = result.energy_ev;
    const bool valid = energies.size() == 5 && std::ranges::is_sorted(energies) &&
                       std::ranges::all_of(energies, [](double x) { return std::isfinite(x); });
    s.check_invariant("signed_spectrum", valid ? 0. : 1., 0., "1", "Five ordered finite roots");
    s.check_invariant("max_residual", std::ranges::max(result.residual_norm_ha), 1e-9, "Ha", "Normalized residual");
    s.metric("first_root", energies.at(0), "eV");
    if (n == 80)
    {
        // PySCF 2.15.1, UADCIP.gen_matvec, Hermitian Davidson, energies in eV.
        constexpr std::array roots{15.913928067508149, 15.91392806750844, 15.944784742057958, 15.944784742058033,
                                   15.974541143312779};
        for (std::size_t i = 0; i < roots.size(); ++i)
        {
            s.check_oracle("root_" + std::to_string(i + 1), energies.at(i), roots[i], 1e-5, 0., "eV",
                           "PySCF 2.15.1, H80+");
        }
    }
}
} // namespace
