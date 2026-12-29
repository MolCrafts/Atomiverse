/// @file cpu/planewave/internal/occupied_overlap.cpp
/// @brief Overlaps between plane-wave states at neighbouring k-points.

#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"

#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::pw::internal
{

namespace
{
/// One map key per integer triple (|h|, |k|, |l| < 2^20).
std::int64_t key(int h, int k, int l)
{
    constexpr std::int64_t offset = 1 << 20;
    return ((h + offset) << 42) | ((k + offset) << 21) | (l + offset);
}
} // namespace

linalg::CplxMatrix occupied_overlap(const GVectorList& bra, const std::vector<std::complex<AccReal>>& bra_coefficients,
                                    const GVectorList& ket, const std::vector<std::complex<AccReal>>& ket_coefficients,
                                    int n_occ, const std::array<int, 3>& shift)
{
    const std::size_t n = n_occ;
    const std::size_t ng = bra.count();
    const std::size_t ng_ket = ket.count();
    if (n_occ < 1 || bra_coefficients.size() != n * ng || ket_coefficients.size() != n * ng_ket)
        throw std::invalid_argument("PW overlap: coefficients do not match the G-sphere");
    std::unordered_map<std::int64_t, std::size_t> position;
    position.reserve(2 * ng_ket);
    for (std::size_t g = 0; g < ng_ket; ++g)
        position.emplace(key(ket.h[g], ket.k[g], ket.l[g]), g);

    using linalg::CplxMatrix;
    auto left = CplxMatrix::from_shape({ng, n});
    CplxMatrix right = xt::zeros<std::complex<double>>({ng, n});
    for (std::size_t g = 0; g < ng; ++g)
    {
        for (std::size_t b = 0; b < n; ++b)
            left(g, b) = bra_coefficients[b * ng + g];
        const auto found = position.find(key(bra.h[g] + shift[0], bra.k[g] + shift[1], bra.l[g] + shift[2]));
        if (found != position.end())
        {
            for (std::size_t b = 0; b < n; ++b)
                right(g, b) = ket_coefficients[b * ng_ket + found->second];
        }
    }
    return linalg::c_dagger_mul(left, right);
}

} // namespace ATV::cpu::pw::internal
