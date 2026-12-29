#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::vib::internal
{
// Check both the supplied square and the real embedding before allocating either.
inline std::size_t phonon_dimension(int n, int na, int nb, int nc)
{
    if (na < 1 || nb < 1 || nc < 1)
        throw std::invalid_argument("PhononDispersion: supercell factors na,nb,nc must be ≥ 1");
    if (n <= 0)
        throw std::invalid_argument("PhononDispersion: unit cell has no atoms");
    constexpr int limit = std::numeric_limits<int>::max();
    if (n > limit / 6 || n > limit / 3 / na / nb / nc)
        throw std::invalid_argument("PhononDispersion: supercell exceeds the index range");
    const int dim = 3 * n * na * nb * nc;
    const auto largest = static_cast<std::size_t>(std::max(dim, 6 * n));
    if (largest > std::numeric_limits<std::size_t>::max() / sizeof(double) / largest)
        throw std::invalid_argument("PhononDispersion: dense matrix exceeds the byte range");
    return static_cast<std::size_t>(dim);
}
} // namespace ATV::cpu::vib::internal
