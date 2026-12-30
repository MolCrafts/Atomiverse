#pragma once

#include "atomiverse/cpu/scf/internal/integrals.h"
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
// χ_s = χ_c C with center-independent C. Project only the trailing AO pair,
// leaving all leading nuclear indices in atom-major Cartesian order.
template <std::size_t Rank>
xt::xtensor<double, Rank> deriv_to_spherical(const xt::xtensor<double, Rank>& d_cart, const xt::xtensor<double, 2>& c2s)
{
    // Each spherical AO has support only on its own Cartesian shell.
    // Keep every nonzero coefficient of the stored transform, including
    // normalization, in Cartesian order for both sides of the product.
    const int n_cart = static_cast<int>(c2s.shape(0));
    const int n_sph = static_cast<int>(c2s.shape(1));
    std::vector<std::vector<std::pair<int, double>>> columns(n_sph);
    for (int j = 0; j < n_sph; ++j)
    {
        for (int k = 0; k < n_cart; ++k)
        {
            if (c2s(k, j) != 0.0)
                columns[j].emplace_back(k, c2s(k, j));
        }
    }

    auto shape = d_cart.shape();
    shape[Rank - 2] = shape[Rank - 1] = n_sph;
    auto d_sph = xt::xtensor<double, Rank>::from_shape(shape);
    const auto blocks = d_cart.size() / (c2s.shape(0) * c2s.shape(0));
#pragma omp parallel if (blocks > 1)
    {
        std::vector<double> row(n_cart);
#pragma omp for collapse(2) schedule(static)
        for (std::size_t block = 0; block < blocks; ++block)
        {
            for (int i = 0; i < n_sph; ++i)
            {
                std::ranges::fill(row, 0.0);
                for (const auto& [k, coeff] : columns[i])
                {
                    const auto* src = d_cart.data() + (block * n_cart + k) * n_cart;
                    for (int l = 0; l < n_cart; ++l)
                        row[l] += coeff * src[l];
                }
                for (int j = 0; j < n_sph; ++j)
                {
                    double sum = 0;
                    for (const auto& [l, coeff] : columns[j])
                        sum += row[l] * coeff;
                    d_sph.data()[(block * n_sph + i) * n_sph + j] = sum;
                }
            }
        }
    }
    return d_sph;
}

// Trace dual of Cᵀ O C. Borrow a Cartesian input, otherwise keep the
// expanded density in caller-owned storage for the whole quartet traversal.
inline const xt::xtensor<double, 2>& cartesian_density(const IntegralView& pack,
                                                       std::reference_wrapper<const xt::xtensor<double, 2>> density,
                                                       xt::xtensor<double, 2>& storage)
{
    if (!pack.spherical())
        return density.get();
    storage = xt::linalg::dot(pack.c2s, xt::linalg::dot(density.get(), xt::transpose(pack.c2s)));
    return storage;
}
} // namespace ATV::cpu::scf::internal
