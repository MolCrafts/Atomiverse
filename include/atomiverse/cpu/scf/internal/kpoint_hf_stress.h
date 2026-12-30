/// @file
/// @brief Fixed-fractional-coordinate derivatives of the periodic Gaussian quadrature.
#pragma once
#include "atomiverse/cpu/scf/internal/kpoint_hf.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include <numbers>

namespace ATV::cpu::scf::internal
{
using Strain = std::array<double, 6>;
using GridPanel = std::vector<std::complex<double>>;

/// @brief Evaluated occupied columns, one spin and k point, column major.
struct OccupiedPanel
{
    GridPanel coefficients;
    int count = 0;
};

inline void add_trace(Strain& dst, double weight)
{
    for (int d = 0; d < 3; ++d)
        dst[d] += weight;
}

inline void add_dyad(Strain& dst, const Vec3& q, double weight)
{
    for (int d = 0; d < 3; ++d)
        dst[d] += weight * q[d] * q[d];
    dst[3] += weight * q[0] * q[1];
    dst[4] += weight * q[0] * q[2];
    dst[5] += weight * q[1] * q[2];
}

/// @brief Q = G + k2 - k1, wrapped in the FFT reciprocal parallelepiped.
/// Leave exact half-grid ties in their original bin under cell deformation.
inline Vec3 wrapped_wavevector(const Mat3& h, const Mat3& b, const int mesh[3], const double* g, const Vec3& shift)
{
    Vec3 q{g[0] + shift[0], g[1] + shift[1], g[2] + shift[2]};
    for (int d = 0; d < 3; ++d)
    {
        double bin = 0.;
        for (int j = 0; j < 3; ++j)
            bin += h(j, d) * q[j];
        if (std::abs(bin) > std::numbers::pi * mesh[d] * (1. + 1e-12))
        {
            for (int j = 0; j < 3; ++j)
                q[j] -= std::copysign(static_cast<double>(mesh[d]), bin) * b(j, d);
        }
    }
    return q;
}

/// @brief Evaluate one Bloch grid or contract strain derivatives with one AO adjoint per k point.
Strain collocate(std::span<const native::Shell> shells, std::span<const std::array<double, 3>> images, const Box& box,
                 std::array<int, 3> mesh, std::span<const double> coords, std::span<const std::array<double, 3>> kpts,
                 GridPanel& ao, GridPanel* gradient, std::span<const GridPanel> adjoints);

/// @brief Discrete Coulomb, attraction and same-spin exchange strain derivative [Ha].
Strain grid_strain(const Box& box, std::array<int, 3> mesh, std::span<const native::Shell> shells,
                   std::span<const std::array<double, 3>> images, std::span<const std::array<double, 3>> kpts,
                   std::span<const double> coords, std::span<const double> gv, std::span<GridPanel> ao,
                   std::span<const double> coul_j, std::span<const double> coul_k, const GridPanel& vnuc,
                   const GridPanel& hartree, const Strain& probe, std::span<const OccupiedPanel> occupied,
                   KpointFft& fft);
} // namespace ATV::cpu::scf::internal
