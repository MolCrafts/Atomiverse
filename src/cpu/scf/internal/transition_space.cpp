#include "atomiverse/cpu/scf/internal/transition_space.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "atomiverse/core/unit_constants.h"

namespace ATV::cpu::scf::internal {

TransitionSpace::TransitionSpace(const RealVector& occupied,
                                 const RealVector& virtuals, int n_core) {
    if (n_core < 1 || n_core > static_cast<int>(occupied.size()))
        throw std::invalid_argument("TDDFT::cvs requires 1 <= n_core <= n_occ");
    std::vector<int> order(occupied.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int p, int q) { return occupied(p) < occupied(q); });
    order.resize(n_core);
    std::sort(order.begin(), order.end());
    pairs_.reserve(n_core * virtuals.size());
    for (int a = 0; a < static_cast<int>(virtuals.size()); ++a)
        for (int i : order)
            pairs_.push_back({a, i, virtuals(a) - occupied(i)});
}

TransitionSpace::TransitionSpace(const RealVector& occupied,
                                 const RealVector& virtuals, double min_ev,
                                 double max_ev) {
    if (!std::isfinite(min_ev) || !std::isfinite(max_ev) || min_ev > max_ev)
        throw std::invalid_argument(
            "TDDFT::rew requires finite min_ev <= max_ev");
    for (int a = 0; a < static_cast<int>(virtuals.size()); ++a)
        for (int i = 0; i < static_cast<int>(occupied.size()); ++i) {
            const double gap = virtuals(a) - occupied(i);
            const double ev = gap * units::kHartreeInEv;
            if (min_ev <= ev && ev <= max_ev)
                pairs_.push_back({a, i, gap});
        }
    if (pairs_.empty())
        throw std::invalid_argument(
            "TDDFT::rew window contains no transitions");
}
} // namespace ATV::cpu::scf::internal
