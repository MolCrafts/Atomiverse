/// @file core/internal/cartesian_hessian.h
/// @brief Host validation for supplied molecular and supercell force constants.
#pragma once

#include <cmath>
#include <stdexcept>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::internal
{
inline void validate_cartesian_hessian(const xt::xtensor<double, 2>& h, std::size_t dim)
{
    if (h.shape(0) != dim || h.shape(1) != dim)
        throw std::invalid_argument("Expected a [3N,3N] Cartesian Hessian");
    for (std::size_t i = 0; i < dim; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            if (!std::isfinite(h(i, j)) || h(i, j) != h(j, i))
            {
                throw std::invalid_argument("Cartesian Hessian must be finite and symmetric");
            }
        }
    }
}
} // namespace ATV::internal
