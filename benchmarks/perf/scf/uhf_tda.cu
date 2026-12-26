#include "atomiverse/cuda/scf/tdhf.cuh"
#include "uhf_tda.h"

namespace {
using namespace atv_perf;
using namespace ATV::cuda::scf;

ATV_PERF_CASE(s, {"scf.uhf-tda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Fresh water cation UHF + TDA, Cartesian STO-3G",
                  {"cold"}}) {
    uhf_tda::measure(s, [](ATV::cpu::Frame& frame) {
        UHF mf(ATV::cpu::scf::BasisSet::STO3G, 5, 4, 1, 1e-12, 200, 0., false);
        mf.run(frame);
        return std::pair{mf.energy(), TDA<UHF>{mf}.run(22).energy_ev.front()};
    });
}
} // namespace
