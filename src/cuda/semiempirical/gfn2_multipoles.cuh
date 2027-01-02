/// @file cuda/semiempirical/gfn2_multipoles.cuh
/// @brief Directed GFN2 multipole derivatives (Bannwarth et al., JCTC 2019).
#pragma once
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include <cmath>

namespace ATV::cuda::semiempirical::internal::gfn2
{
// Contract the partner moments against the field and field gradient at
// the centre. Packed off-diagonal quadrupoles represent both entries.
__device__ inline void multipoles(const double* r, double r2, double radius, double q, const double* mu,
                                  const double* theta, double* v)
{
    using namespace ATV::cpu::semiempirical::basis_data;
    static_assert(kGfn2AesDmp3 == 3 && kGfn2AesDmp5 == 4);
    const double distance = sqrt(r2);
    const double a2 = radius * radius;
    const double g3 = 1. / (r2 * distance + 6 * a2 * radius);
    const double g5 = 1. / ((r2 * r2 + 6 * a2 * a2) * distance);
    const double dot = r[0] * mu[0] + r[1] * mu[1] + r[2] * mu[2];
    v[0] += g3 * dot;
    for (int k = 0; k < 3; ++k)
        v[1 + k] += g5 * r2 * mu[k] - (g3 * q + 3 * g5 * dot) * r[k];
    const double rr[] = {r[0] * r[0], 2 * r[0] * r[1], r[1] * r[1], 2 * r[0] * r[2], 2 * r[1] * r[2], r[2] * r[2]};
    for (int k = 0; k < 6; ++k)
    {
        v[0] += g5 * rr[k] * theta[k];
        v[4 + k] += g5 * q * rr[k];
    }
}

// AES and AXC are homogeneous of degree two. Half the contraction of
// moments with their derivatives counts each pair and each site once.
__device__ inline double local_moments(double q, const double* mu, const double* theta, double dipole,
                                       double quadrupole, const double* v, double* vmu, double* vtheta)
{
    double energy = q * v[0];
    for (int k = 0; k < 3; ++k)
    {
        vmu[k] = v[1 + k] + 2 * dipole * mu[k];
        energy += vmu[k] * mu[k];
    }
    for (int k = 0; k < 6; ++k)
    {
        const double scale = k == 0 || k == 2 || k == 5 ? 2. : 4.;
        vtheta[k] = v[4 + k] + scale * quadrupole * theta[k];
        energy += vtheta[k] * theta[k];
    }
    return 0.5 * energy;
}
} // namespace ATV::cuda::semiempirical::internal::gfn2
