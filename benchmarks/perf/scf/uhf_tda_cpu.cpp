/// Fresh water cation UHF and all spin-conserving STO-3G TDA roots.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/methods.h"
#include "water_chain.h"

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.uhf-tda-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh water cation UHF + TDA, Cartesian STO-3G",
                  {"cold"}}) {
    const auto prototype = water_chain::make(1);
    double energy = 0., first = 0.;
    auto solve = [&] {
        auto frame = prototype;
        UHF mf(BasisSet::STO3G, 5, 4, 1, 1e-12, 200);
        mf.init_guess = InitGuess::MINAO;
        mf.conv_tol_grad = 1e-10;
        mf.run(frame);
        energy = mf.energy();
        first = TDA<UHF>{mf}.run(22).energy_ev.front();
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    constexpr auto source =
        "PySCF 2.15.1 regressions/scf/tddft/uhf-tda-water.json";
    s.check_oracle("uhf", energy, -74.65589871362087, 1e-6, 0., "Ha", source);
    s.check_oracle("first_root", first,
                   0.08638101598126702 * ATV::units::kHartreeInEv, 1e-4, 0.,
                   "eV", source);
}
} // namespace
