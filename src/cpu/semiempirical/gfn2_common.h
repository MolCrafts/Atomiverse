/// @file src/cpu/semiempirical/gfn2_common.h
/// @brief GFN2-xTB scalar functions shared by the energy and its derivatives.
#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "xtb_basis.h"
#include <array>
#include <cmath>
#include <span>

namespace ATV::cpu::semiempirical::internal::gfn2
{
using basis_data::Gfn2ElementRow;
using basis_data::kGfn2AesDmp3;
using basis_data::kGfn2AesDmp5;
using basis_data::kGfn2CnKa;
using basis_data::kGfn2CnKb;
using basis_data::kGfn2CnShift;

inline constexpr double kBohr = units::kAngstromInBohr;

inline bool is_finite(double x) { return std::isfinite(x); }

inline int active_columns(std::span<const double> occupations)
{
    int count = static_cast<int>(occupations.size());
    while (count && occupations[static_cast<std::size_t>(count - 1)] == 0.)
        --count;
    return count;
}

// Scale the active columns by sqrt(f) for the symmetric density product.
inline void weight_orbitals(const linalg::RealMatrix& c, std::span<const double> occupations, int active,
                            linalg::RealMatrix& weighted)
{
    const auto n = c.shape()[0];
    for (int j = 0; j < active; ++j)
    {
        const double weight = std::sqrt(occupations[static_cast<std::size_t>(j)]);
        for (std::size_t i = 0; i < n; ++i)
            weighted(i, j) = weight * c(i, j);
    }
}

// Radius of the H⁰ distance polynomial Π(R) [Bohr].
inline double rpoly_of(const Gfn2ElementRow& e) { return e.rpoly * kBohr; }

// GFN2 coordination number CN' (Bannwarth et al. 2019): double-exponential
// counting f(R) = [1 + e^{-k_a(R0/R - 1)}]^{-1} [1 + e^{-k_b((R0+R_s)/R - 1)}]^{-1}
// with R0 = 4/3 (R_A^cov + R_B^cov) [Bohr], k_a = 10, k_b = 20, R_s = 2 Bohr.
inline double cn_count(double r, double r0)
{
    if (r < 1e-12)
        return 0;
    const double rco = (4.0 / 3.0) * r0;
    const double fa = 1.0 / (1.0 + std::exp(-kGfn2CnKa * (rco / r - 1.0)));
    const double fb = 1.0 / (1.0 + std::exp(-kGfn2CnKb * ((rco + kGfn2CnShift) / r - 1.0)));
    return fa * fb;
}

inline double dcn_count_dr(double r, double r0)
{
    if (r < 1e-12)
        return 0;
    const double rco = (4.0 / 3.0) * r0;
    const double ea = std::exp(-kGfn2CnKa * (rco / r - 1.0));
    const double eb = std::exp(-kGfn2CnKb * ((rco + kGfn2CnShift) / r - 1.0));
    const double fa = 1.0 / (1.0 + ea);
    const double fb = 1.0 / (1.0 + eb);
    // df/dr = -e k R0' / r^2 / (1+e)^2 for each factor.
    const double dfa = -fa * fa * ea * kGfn2CnKa * rco / (r * r);
    const double dfb = -fb * fb * eb * kGfn2CnKb * (rco + kGfn2CnShift) / (r * r);
    return dfa * fb + fa * dfb;
}

inline void traceless_quad(const double Q[6], double T[6])
{
    const double tr = 0.5 * (Q[0] + Q[2] + Q[5]);
    T[0] = 1.5 * Q[0] - tr;
    T[1] = 1.5 * Q[1];
    T[2] = 1.5 * Q[2] - tr;
    T[3] = 1.5 * Q[3];
    T[4] = 1.5 * Q[4];
    T[5] = 1.5 * Q[5] - tr;
}

inline void origin_shift_quad(const double Q[6], const double D[3], const double* R, double s, double tq[6])
{
    // Traceless 3/2-form of ⟨(r−R)⊗(r−R)⟩ from origin-0 integrals.
    double qs[6];
    qs[0] = Q[0] - 2.0 * R[0] * D[0] + R[0] * R[0] * s;
    qs[1] = Q[1] - R[0] * D[1] - R[1] * D[0] + R[0] * R[1] * s;
    qs[2] = Q[2] - 2.0 * R[1] * D[1] + R[1] * R[1] * s;
    qs[3] = Q[3] - R[0] * D[2] - R[2] * D[0] + R[0] * R[2] * s;
    qs[4] = Q[4] - R[1] * D[2] - R[2] * D[1] + R[1] * R[2] * s;
    qs[5] = Q[5] - 2.0 * R[2] * D[2] + R[2] * R[2] * s;
    traceless_quad(qs, tq);
}

/// v·Θ·v of a packed quadrupole.
inline double rthr(const std::array<double, 6>& t, const double v[3])
{
    return t[0] * v[0] * v[0] + 2.0 * t[1] * v[0] * v[1] + t[2] * v[1] * v[1] + 2.0 * t[3] * v[0] * v[2] +
           2.0 * t[4] * v[1] * v[2] + t[5] * v[2] * v[2];
}

/// o = Θ·v.
inline void thv(const std::array<double, 6>& t, const double v[3], double o[3])
{
    o[0] = t[0] * v[0] + t[1] * v[1] + t[3] * v[2];
    o[1] = t[1] * v[0] + t[2] * v[1] + t[4] * v[2];
    o[2] = t[3] * v[0] + t[4] * v[1] + t[5] * v[2];
}

inline double dot3(const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }

/// f_n(R) and its partial derivatives in R and R0.
inline void damp(double r, double rr0, double an, double& fn, double& dfdr, double& dfdr0)
{
    static_assert(kGfn2AesDmp3 == 3 && kGfn2AesDmp5 == 4);
    const double ratio = rr0 / r;
    const double square = ratio * ratio;
    const double xa = square * (an == 3 ? ratio : square);
    fn = 1.0 / (1.0 + 6.0 * xa);
    dfdr = 6.0 * an * fn * fn * xa / r;
    dfdr0 = -6.0 * an * fn * fn * xa / rr0;
}
} // namespace ATV::cpu::semiempirical::internal::gfn2
