/// @file cpu/scf/internal/ao_transform.h
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/misc/xmanipulation.hpp>

namespace ATV::cpu::scf::internal
{

// Csp is shell-local. For A = Csp (density) or Cspᵀ (operator),
// form T = M Aᵀ and A T in O(nnz(A) (rows(A) + cols(A))) work.
// Skip only exact zeros.
inline linalg::RealMatrix transform_ao_matrix(const linalg::RealMatrix& M, const auto& A)
{
    const auto [rows, cols] = A.shape();
    linalg::RealMatrix T = xt::zeros<double>({cols, rows});
    linalg::RealMatrix result = xt::zeros<double>({rows, rows});
    for (std::size_t i = 0; i < rows; ++i)
    {
        for (std::size_t k = 0; k < cols; ++k)
        {
            const double a = A(i, k);
            if (a != 0.0)
            {
                for (std::size_t j = 0; j < cols; ++j)
                    T(j, i) += a * M(j, k);
            }
        }
    }
    for (std::size_t i = 0; i < rows; ++i)
    {
        for (std::size_t k = 0; k < cols; ++k)
        {
            const double a = A(i, k);
            if (a != 0.0)
            {
                for (std::size_t j = 0; j < rows; ++j)
                    result(i, j) += a * T(k, j);
            }
        }
    }
    return result;
}

} // namespace ATV::cpu::scf::internal
