#include "atomiverse/cuda/scf/tdhf.cuh"
#include "uhf_tda.h"

namespace {
using namespace atv_perf;
using namespace ATV::cuda::scf;

ATV_PERF_CASE(s, {"scf.uhf-tda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Fresh cation UHF + TDA, Cartesian STO-3G",
                  {"cold", "h32"}}) {
    uhf_tda::measure(s, [](ATV::cpu::Frame& frame, int alpha, int beta,
                           double tol, int roots) {
        UHF mf(ATV::cpu::scf::BasisSet::STO3G, alpha, beta, 1, tol,
               water_chain::kMaxIterations, 0., false);
        mf.calc_energy(frame);
        return std::tuple{mf.energy(), mf.iterations(),
                          TDA<UHF>{mf}.solve(roots)};
    });
}
} // namespace
