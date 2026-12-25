#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rt_td.h"
#include "water_chain.h"

namespace {
using namespace atv_perf;
namespace wc = atv_perf::water_chain;
ATV_PERF_CASE(s, {"scf.rt-tdhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF and impulse propagation on an STO-3G water chain",
                  {"warm"},
                  0.03,
                  1e-4}) {
    const int waters = s.size(16);
    if (waters < 1)
        throw UsageError("--size must be positive");
    const auto steps = s.steps(10);
    auto frame = wc::make(waters);
    ATV::cpu::scf::RHF hf(ATV::cpu::scf::BasisSet::STO3G, 0, wc::kScfTol,
                          wc::kMaxIterations);
    ATV::cpu::scf::RTTDHF rt(hf, .01, steps, {0., 0., 1e-4}, false, steps);
    auto run = [&] {
        hf.reset_history();
        const auto trace = rt.run(frame);
        if (std::abs(trace.samples.back().electrons - 10 * waters) > 1e-9)
            throw std::runtime_error("RTTDHF electron count drift");
    };
    s.warmup(run);
    s.measure(steps, "step", run);
    s.metric("nao", 7 * waters, "count");
    s.metric("steps_per_call", steps, "count");
    s.metric("dense_eri_bytes", 8 * std::pow(7. * waters, 4), "bytes");
}
} // namespace
