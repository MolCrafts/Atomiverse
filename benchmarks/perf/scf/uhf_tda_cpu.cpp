/// Fresh water cation UHF and all spin-conserving STO-3G TDA roots.
#include "atomiverse/cpu/scf/methods.h"
#include "uhf_tda.h"

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.uhf-tda-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh water cation UHF + TDA, Cartesian STO-3G",
                  {"cold"}}) {
    uhf_tda::measure(s, [](ATV::cpu::Frame& frame) {
        UHF mf(BasisSet::STO3G, 5, 4, 1, 1e-12, 200);
        mf.init_guess = InitGuess::MINAO;
        mf.conv_tol_grad = 1e-12;
        mf.run(frame);
        return std::pair{mf.energy(), TDA<UHF>{mf}.run(22).energy_ev.front()};
    });
}
} // namespace
