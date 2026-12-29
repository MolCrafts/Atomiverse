/// @file cpu/scf/internal/xc_density.h
/// @brief Real symmetric-density contraction. AO and P are column-major; no
///        density clipping.
#pragma once

#include "atomiverse/cpu/linalg/internal/blas.h"
#include <algorithm>

namespace ATV::cpu::scf::internal
{

/// Contract one compact AO block into raw per-spin rho, gradient and tau.
/// Scratch T has ng*m entries; gradient is direction-major (3*ng).
/// Null gradient/tau skips that channel. P must be real symmetric.
inline void contract_xc_density(int ng, int m, const double* ao, const double* const dao[3], const double* p, double* t,
                                double* rho, double* grad, double* tau)
{
    using linalg::internal::gemm;
    gemm('N', 'N', ng, m, m, 1.0, ao, ng, p, m, 0.0, t, ng);
    std::fill_n(rho, ng, 0.0);
    for (int k = 0; k < m; ++k)
    {
        for (int g = 0; g < ng; ++g)
            rho[g] += ao[k * ng + g] * t[k * ng + g];
    }
    if (grad)
    {
        std::fill_n(grad, 3 * ng, 0.0);
        for (int d = 0; d < 3; ++d)
        {
            for (int k = 0; k < m; ++k)
            {
                for (int g = 0; g < ng; ++g)
                    grad[d * ng + g] += 2.0 * dao[d][k * ng + g] * t[k * ng + g];
            }
        }
    }
    if (tau)
    {
        std::fill_n(tau, ng, 0.0);
        for (int d = 0; d < 3; ++d)
        {
            gemm('N', 'N', ng, m, m, 1.0, dao[d], ng, p, m, 0.0, t, ng);
            for (int k = 0; k < m; ++k)
            {
                for (int g = 0; g < ng; ++g)
                    tau[g] += 0.5 * dao[d][k * ng + g] * t[k * ng + g];
            }
        }
    }
}

} // namespace ATV::cpu::scf::internal
