/// Fresh cation UHF and all spin-conserving STO-3G TDA roots.
#include "atomiverse/cpu/scf/methods.h"
#include "uhf_tda.h"

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.uhf-tda-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh cation UHF + TDA, Cartesian STO-3G",
                  {"cold", "h32"}}) {
    uhf_tda::measure(s,
                     [](ATV::cpu::Frame& frame, int alpha, int beta, double tol,
                        int roots, double& energy, int& iterations) {
                         UHF mf(BasisSet::STO3G, alpha, beta, 1, tol,
                                water_chain::kMaxIterations);
                         mf.init_guess = InitGuess::MINAO;
                         mf.conv_tol_grad = tol;
                         mf.run(frame);
                         energy = mf.energy();
                         iterations = mf.iterations();
                         return TDA<UHF>{mf}.run(roots);
                     });
}
} // namespace
