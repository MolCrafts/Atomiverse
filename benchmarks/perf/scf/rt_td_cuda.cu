#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"
#include "rt_td_benchmark.h"

namespace {
using namespace atv_perf;
namespace wc = atv_perf::water_chain;
ATV_PERF_CASE(s, {"scf.rt-tdhf-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "RHF and impulse propagation on an STO-3G water chain",
                  {"warm", "frozen"},
                  0.03,
                  1e-4}) {
    ATV::cuda::scf::RHF hf(ATV::cpu::scf::BasisSet::STO3G, 0, wc::kScfTol,
                           wc::kMaxIterations, 0., false);
    wc::measure_impulse<ATV::cuda::scf::RTTDHF>(s, hf);
}
} // namespace
