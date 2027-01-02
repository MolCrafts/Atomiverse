/// @file cpu/record/cube_basis.h
#pragma once

#include <stdexcept>

#include "atomiverse/cpu/scf/mean_field_method.h"

namespace ATV::cpu::recorder::internal
{

// A result handle can predate the solve. Check the live spatial AO layout
// at each write, including square transforms (e.g. spherical s and p).
inline const xt::xtensor<double, 2>* cube_transform(const scf::MeanFieldOutputs& handle, std::size_t n_ao)
{
    const auto n_cart = handle.shells->size();
    const auto* transform = handle.c2s.get();
    if (transform && transform->size() != 0)
    {
        if (transform->shape()[0] != n_cart || transform->shape()[1] != n_ao)
        {
            throw std::invalid_argument(
                "Cube writer: c2s must have one row per Cartesian function and one column per determinant AO");
        }
        return transform;
    }
    if (n_cart != n_ao)
        throw std::invalid_argument("Cube writer: supply c2s when Cartesian and determinant AO counts differ");
    return nullptr;
}

} // namespace ATV::cpu::recorder::internal
