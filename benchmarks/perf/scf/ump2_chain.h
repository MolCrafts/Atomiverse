/// @file benchmarks/perf/scf/ump2_chain.h
/// @brief Common cation geometry and initial spin densities outside timing.
#pragma once
#include "atomiverse/cpu/scf/uhf.h"
#include "water_chain.h"
#include <iostream>
#include <optional>
#include <utility>

namespace atv_perf::water_chain {
// Energy convergence alone leaves DIIS orbital errors in the MP2 gaps.
inline void reset_host(std::optional<ATV::cpu::scf::UHF>& host, int alpha) {
    host.emplace(ATV::cpu::scf::BasisSet::STO3G, alpha, alpha - 1, 1, 1e-12,
                 kMaxIterations);
    host->conv_tol_grad = 1e-10;
}

inline auto cation(Session& s) {
    using namespace ATV;
    const int waters = s.size(4);
    if (waters < 1 || waters > 32
        || planned_bytes(7 * waters) > 4.0 * (1ULL << 30))
        throw UsageError("water chain outside 4 GiB dense workspace budget");
    const int alpha = 5 * waters, beta = alpha - 1;
    constexpr auto basis = cpu::scf::BasisSet::STO3G;
    auto frame = make(waters);
    // Align the chain with the molecular dipoles to distinguish its ends.
    for (int i = 0; i < 3 * waters; ++i) {
        frame.span(kAtom_z)[i] += frame.span(kAtom_x)[i];
        frame.span(kAtom_x)[i] = 0;
    }
    if (s.variant() == "seeded") {
        const auto n = static_cast<std::size_t>(7 * waters);
        cpu::scf::SCFInitialGuess guess;
        for (auto* density : {&guess.P_alpha, &guess.P_beta}) {
            density->resize({n, n});
            for (double& value : *density)
                if (!(std::cin >> value) || !std::isfinite(value))
                    throw UsageError(
                        "expected two finite spin density matrices on stdin");
        }
        guess.has_alpha = guess.has_beta = true;
        return std::pair{std::move(frame), std::move(guess)};
    }
    // Prepare the common open-shell density outside the timed pair.
    // Both solvers still canonicalize their own orbitals before MP2.
    cpu::scf::UHF seed(basis, alpha, beta, 1, 1e-12, kMaxIterations);
    seed.conv_tol_grad = 1e-12;
    seed.calc_energy(frame);
    if (!seed.converged())
        throw std::runtime_error("UHF seed did not converge");
    using Spin = cpu::scf::SlaterDeterminant::Spin;
    cpu::scf::SCFInitialGuess guess{seed.determinant().density(Spin::alpha),
                                    seed.determinant().density(Spin::beta),
                                    true, true};
    return std::pair{std::move(frame), std::move(guess)};
}
} // namespace atv_perf::water_chain
