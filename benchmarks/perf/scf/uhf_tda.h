#pragma once

#include <utility>

#include "atomiverse/core/units.h"
#include "water_chain.h"

namespace atv_perf::uhf_tda {

/// Measure a fresh UHF solve and the complete water cation spectrum.
template <class Solve>
void measure(Session& s, Solve solve) {
    const auto prototype = water_chain::make(1);
    std::pair<double, double> energies;
    auto sample = [&] {
        auto frame = prototype;
        energies = solve(frame);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    constexpr auto source =
        "PySCF 2.15.1 regressions/scf/tddft/uhf-tda-water.json";
    s.check_oracle("uhf", energies.first, -74.65589871362087, 1e-6, 0., "Ha",
                   source);
    s.check_oracle("first_root", energies.second,
                   0.08638101598126702 * ATV::units::kHartreeInEv, 1e-4, 0.,
                   "eV", source);
}
} // namespace atv_perf::uhf_tda
