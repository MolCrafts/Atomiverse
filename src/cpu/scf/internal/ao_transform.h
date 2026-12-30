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
inline void transform_ao_matrix(const linalg::RealMatrix& M, const auto& A, linalg::RealMatrix& T,
                                linalg::RealMatrix& result)
{
    const auto [rows, cols] = A.shape();
    T.resize({cols, rows});
    result.resize({rows, rows});
    T.fill(0.);
    result.fill(0.);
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
}

inline linalg::RealMatrix transform_ao_matrix(const linalg::RealMatrix& M, const auto& A)
{
    linalg::RealMatrix work;
    linalg::RealMatrix result;
    transform_ao_matrix(M, A, work, result);
    return result;
}

} // namespace ATV::cpu::scf::internal
