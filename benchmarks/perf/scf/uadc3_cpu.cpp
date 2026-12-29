#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "uhf_tda.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

// atv_perf run --case scf.uadc3-ee-cpu --size 32 --threads 1 --repeats 5
// H32+ (16 alpha, 15 beta), fresh MINAO UHF + four EE roots, Cartesian STO-3G.
// Python calls on AMD EPYC 9655, one busy thread each, best of five alternating
// samples after warm-up. Atomiverse 63.8473 s, PySCF 2.15.1 37.3691 s
// (UADCEE.gen_matvec, davidson1 lindep=1e-22, full residual <= 1e-9 Ha).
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
    if (e.size() != 4 || !std::ranges::is_sorted(e) ||
        !std::ranges::all_of(e, [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("invalid neutral ADC(3) spectrum");
    s.check_invariant("residual", std::ranges::max(result.residual_norm_ha), 1e-9, "Ha",
                      "Full secular residual of each normalized root");
    s.metric("lowest", e.front(), "eV");
}
} // namespace
