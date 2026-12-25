/// @file benchmarks/perf/scf/rpa_cpu.cpp
/// @brief Full RHF and direct RPA on Cartesian STO-3G water chains.
#include <numeric>

#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rpa.h"
#include "water_chain.h"

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.rpa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF + direct RPA, STO-3G water chain",
                  {"warm"},
                  0.03,
                  1e-4}) {
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1, 32]");
    auto frame = water_chain::make(waters);
    RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
    const DirectRPA<RHF> rpa{hf};
    DirectRPAResult last;
    auto run = [&] {
        hf.reset_history();
        hf.run(frame);
        last = rpa.run();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto& roots = last.omega_ha;
    if (roots.size() != static_cast<std::size_t>(10 * waters * waters)
        || !std::isfinite(last.e_tot)
        || !std::is_sorted(roots.begin(), roots.end()) || roots.front() <= 0)
        throw std::runtime_error("invalid direct RPA result");
    const double sum = std::accumulate(roots.begin(), roots.end(), 0.);
    s.check_invariant("plasmon",
                      std::abs(last.e_corr - 0.5 * (sum - last.tr_A)), 1e-12,
                      "Ha", "Furche plasmon identity");
    s.metric("nao", 7 * waters, "count");
    s.metric("nov", roots.size(), "count");
    s.metric("scf_iterations", hf.iterations(), "count");
}
} // namespace
