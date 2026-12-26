#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ATV::minimizer::internal {
inline void validate_wilson_step(double inverse, double cap) {
    if (!(inverse > 0 && cap > 0 && std::isfinite(inverse)
          && std::isfinite(cap)))
        throw std::invalid_argument(
            "Use finite positive inverse curvature and step bound");
}

// LSQR uses two vectors of length b and three of length x. The transpose
// swaps those lengths, so reserve the larger layout once per fragment.
inline std::size_t wilson_workspace(std::size_t n, std::size_t m) {
    return 2 * (n + m) + std::max(n, m);
}

// Return the connected component representative of each local atom.
// The CPU skips isolated atoms, while CUDA schedules them as zero-row blocks.
inline std::vector<int> fragment_roots(int n, const auto& ordered) {
    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int a) {
        while (a != parent[a]) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    for (auto& r : ordered) {
        if (r.count < 2 || r.count > 4)
            throw std::invalid_argument(
                "Expected a bond, angle or proper torsion");
        for (int j = 0; j < r.count; ++j) {
            int a = r.atom[j];
            if (a < 0 || a >= n)
                throw std::invalid_argument("Supply local bonded atoms");
            parent[root(a)] = root(r.atom[0]);
        }
    }
    for (int i = 0; i < n; ++i)
        parent[i] = root(i);
    return parent;
}
} // namespace ATV::minimizer::internal
