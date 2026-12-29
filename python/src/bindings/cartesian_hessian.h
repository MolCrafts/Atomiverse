#pragma once

#include <cmath>
#include <nanobind/ndarray.h>
#include <stdexcept>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::python
{
using CartesianInput = nanobind::ndarray<nanobind::numpy, const double, nanobind::ndim<2>, nanobind::device::cpu>;

/// Own even negatively strided input before releasing the GIL.
inline xt::xtensor<double, 2> copy_cartesian_hessian(const CartesianInput& input, std::size_t dim)
{
    if (input.shape(0) != dim || input.shape(1) != dim)
        throw std::invalid_argument("Expected a [3N,3N] Cartesian Hessian");
    auto h = xt::xtensor<double, 2>::from_shape({dim, dim});
    for (std::size_t i = 0; i < dim; ++i)
    {
        for (std::size_t j = 0; j < dim; ++j)
        {
            const double value = input(i, j);
            if (!std::isfinite(value) || (j < i && value != h(j, i)))
                throw std::invalid_argument("Cartesian Hessian must be finite and symmetric");
            h(i, j) = value;
        }
    }
    return h;
}
} // namespace ATV::python
