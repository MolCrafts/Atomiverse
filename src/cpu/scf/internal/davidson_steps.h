/**
 * @file davidson_steps.h
 * @brief The two vector steps that the lowest-root Davidson solvers of the orbital Hessian share.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal
{

/// @brief Diagonal preconditioner r / (theta - d) with the denominator kept away from zero.
inline RealVector davidson_correction(const RealVector& residual, double theta, const RealVector& diagonal)
{
    RealVector t = xt::zeros<double>({residual.size()});
    for (std::size_t r = 0; r < residual.size(); ++r)
    {
        double denom = theta - diagonal(r);
        if (std::abs(denom) < 1e-8)
            denom = (denom < 0.0) ? -1e-8 : 1e-8;
        t(r) = residual(r) / denom;
    }
    return t;
}

/// @brief Project an orthonormal basis out of `t` in two passes. @return The norm that is left.
inline double project_out(const std::vector<RealVector>& basis, RealVector& t)
{
    for (int pass = 0; pass < 2; ++pass)
    {
        for (const RealVector& v : basis)
        {
            double proj = 0.0;
            for (std::size_t r = 0; r < t.size(); ++r)
                proj += v(r) * t(r);
            for (std::size_t r = 0; r < t.size(); ++r)
                t(r) -= proj * v(r);
        }
    }
    double norm = 0.0;
    for (const double value : t)
        norm += value * value;
    return std::sqrt(norm);
}

} // namespace ATV::cpu::scf::internal
