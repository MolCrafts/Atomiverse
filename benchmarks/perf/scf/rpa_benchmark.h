#pragma once
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rpa.h"
#include "water_chain.h"
#include <numeric>

namespace atv_perf {
template <class Method, class Response>
void measure_rpa(Session& s) {
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1, 32]");
    auto frame = water_chain::make(waters);
    Method hf{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12,
              water_chain::kMaxIterations};
    if constexpr (requires { hf.reset_history(); }) {
        hf.init_guess = ATV::cpu::scf::InitGuess::Hcore;
        hf.damping_factor = 0;
        hf.diis_start_iter = 1;
        hf.diis_max_vectors = 8;
    } else
        hf.with_gradient(false);
    const Response rpa{hf};
    ATV::cpu::scf::DirectRPAResult last;
    const bool response = s.variant() == "response";
    if (response)
        hf.run(frame);
    auto run = [&] {
        if (!response) {
            if constexpr (requires { hf.reset_history(); })
                hf.reset_history();
            hf.run(frame);
        }
        last = rpa.run();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto& roots = last.omega_ha;
    if (roots.size() != static_cast<std::size_t>(10 * waters * waters)
        || !std::isfinite(last.e_tot)
        || !std::is_sorted(roots.begin(), roots.end()) || roots.front() <= 0)
        throw std::runtime_error("invalid direct RPA result");
    // Avoid losing low bits in the reference sum of a large spectrum.
    const double sum = std::accumulate(roots.begin(), roots.end(), 0.L);
    s.check_invariant("plasmon",
                      std::abs(last.e_corr - 0.5 * (sum - last.tr_A)), 1e-12,
                      "Ha", "Furche plasmon identity");
    s.metric("occupied", 5 * waters, "count");
    s.metric("virtual", 2 * waters, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("nov", roots.size(), "count");
    s.metric("scf_iterations", hf.iterations(), "count");
}
} // namespace atv_perf
