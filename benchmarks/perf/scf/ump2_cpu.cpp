/// @file benchmarks/perf/scf/ump2_cpu.cpp
/// @brief Complete UHF and UMP2 call from common input densities.
#include "ump2_chain.h"
#include <optional>

namespace {
using namespace ATV;
using namespace atv_perf;
namespace wc = atv_perf::water_chain;

ATV_PERF_CASE(s, {"scf.ump2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU UMP2, STO-3G water-chain cation",
                  {"cold", "warm", "seeded"},
                  0.03,
                  1e-4}) {
    auto [frame, guess] = wc::cation(s);
    const int waters = s.size(4), alpha = 5 * waters;
    std::optional<cpu::scf::UHF> host;
    wc::Result result{};
    const auto run = [&] {
        if (!host || wc::cold(s.variant())) {
            host.emplace(cpu::scf::BasisSet::STO3G, alpha, alpha - 1, 1, 1e-12,
                         wc::kMaxIterations);
            host->conv_tol_grad = 1e-10;
        }
        result = cpu::scf::MP2<cpu::scf::UHF>{*host}.run(frame, &guess);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    wc::require(result);
    s.metric("nao", 7 * waters, "count");
    s.metric("iterations", host->iterations(), "count");
    s.metric("converged", host->converged(), "bool");
    s.metric("e_uhf", host->energy(), "Ha");
    s.metric("e_ss", result.e_corr_ss, "Ha");
    s.metric("e_os", result.e_corr_os, "Ha");
    s.metric("e_corr", result.e_corr, "Ha");
    s.metric("e_tot", result.e_tot, "Ha");
}
} // namespace
