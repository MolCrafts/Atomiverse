#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rt_td.h"
#include "rt_td_benchmark.h"

namespace {
using namespace atv_perf;
namespace wc = atv_perf::water_chain;
ATV_PERF_CASE(s, {"scf.rt-tdhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF and impulse propagation on an STO-3G water chain",
                  {"warm", "frozen"},
                  0.03,
                  1e-4}) {
    ATV::cpu::scf::RHF hf(ATV::cpu::scf::BasisSet::STO3G, 0, wc::kScfTol,
                          wc::kMaxIterations);
    hf.conv_tol_grad = 1e-12;
    hf.max_memory_mb = 22000;
    wc::measure_impulse<ATV::cpu::scf::RTTDHF>(s, hf);
}
} // namespace
