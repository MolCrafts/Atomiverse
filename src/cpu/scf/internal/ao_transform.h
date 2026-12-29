/// @file cpu/scf/internal/ao_transform.h
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>
#include <xtensor/misc/xmanipulation.hpp>

namespace ATV::cpu::scf::internal
{

// Csp is shell-local. For A = Csp (density) or Cspᵀ (operator),
// form T = M Aᵀ and A T in O(nnz(A) (rows(A) + cols(A))) work.
// Skip only exact zeros.
inline void transform_ao_matrix(const linalg::RealMatrix& M, const auto& A, linalg::RealMatrix& result,
                                std::span<double> tmp)
{
    const auto [rows, cols] = A.shape();
    if (tmp.size() < rows * cols)
        throw std::invalid_argument("AO transform: insufficient scratch space");
    result.resize({rows, rows});
    result.fill(0.);
    std::fill_n(tmp.data(), rows * cols, 0.);
    for (std::size_t i = 0; i < rows; ++i)
    {
        for (std::size_t k = 0; k < cols; ++k)
        {
            const double a = A(i, k);
            if (a != 0.0)
            {
                for (std::size_t j = 0; j < cols; ++j)
                    tmp[j + i * cols] += a * M(j, k);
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
                    result(i, j) += a * tmp[k + j * cols];
            }
        }
    }
}

inline linalg::RealMatrix transform_ao_matrix(const linalg::RealMatrix& M, const auto& A)
{
    std::vector<double> tmp(A.size());
    linalg::RealMatrix result;
    transform_ao_matrix(M, A, result, tmp);
    return result;
}

} // namespace ATV::cpu::scf::internal
