#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "uhf_tda.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.uadc3-ee-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh UHF and four neutral ADC(3) roots of a hydrogen chain cation, STO-3G",
                  {"chain"}})
{
    const int atoms = s.size(32);
    const auto prototype = uhf_tda::hydrogen_chain(atoms);
    ADC3Result result;
    auto run = [&] {
        auto frame = prototype;
        UHF mf{BasisSet::STO3G, atoms / 2, atoms / 2 - 1, 1, 1e-11, 200};
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-10);
        mf.calc_energy(frame);
        result = ADC<UHF>{mf}.solve(4);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto& e = result.energy_ev;
    if (e.size() != 4 || !std::is_sorted(e.begin(), e.end()) ||
        !std::ranges::all_of(e, [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("invalid neutral ADC(3) spectrum");
    s.check_invariant("residual", std::ranges::max(result.residual_norm_ha), 1e-9, "Ha",
                      "Full secular residual of each normalized root");
    s.metric("lowest", e.front(), "eV");
}
} // namespace
