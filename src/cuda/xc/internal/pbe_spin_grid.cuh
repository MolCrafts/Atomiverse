/// @file cuda/xc/internal/pbe_spin_grid.cuh
/// @brief Shared spin projection, point evaluation and flux assembly.
#pragma once
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include "atomiverse/electronic/internal/pbe_low_density.h"

namespace ATV::cuda::xc::internal
{
template <SpinDensityPolicy Policy, class Pbe>
__global__ void xc_pbe_spin_kernel(const double* __restrict__ rho_a, const double* __restrict__ rho_b,
                                   double* __restrict__ gax, double* __restrict__ gay, double* __restrict__ gaz,
                                   double* __restrict__ gbx, double* __restrict__ gby, double* __restrict__ gbz,
                                   double* __restrict__ vxc_a, double* __restrict__ vxc_b, double* __restrict__ exc_r,
                                   int nr, Pbe pbe)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr)
        return;

    double ra = rho_a[i];
    double rb = rho_b[i];
    if constexpr (Policy == SpinDensityPolicy::PositivePart)
    {
        // PW step_spin differentiates positive-part spin densities.
        const electronic::internal::ProjectedSpinDensity density(ra, rb);
        ra = density.alpha;
        rb = density.beta;
    }

    if (ra + rb < Pbe::cutoff)
    {
        vxc_a[i] = 0.0;
        vxc_b[i] = 0.0;
        exc_r[i] = 0.0;
        gax[i] = gay[i] = gaz[i] = 0.0;
        gbx[i] = gby[i] = gbz[i] = 0.0;
        return;
    }

    const double gax_i = gax[i];
    const double gay_i = gay[i];
    const double gaz_i = gaz[i];
    const double gbx_i = gbx[i];
    const double gby_i = gby[i];
    const double gbz_i = gbz[i];

    double saa = gax_i * gax_i + gay_i * gay_i + gaz_i * gaz_i;
    double sbb = gbx_i * gbx_i + gby_i * gby_i + gbz_i * gbz_i;
    double sab = gax_i * gbx_i + gay_i * gby_i + gaz_i * gbz_i;
    const auto [epsilon, va, vb, v_aa, v_ab, v_bb] = pbe(ra, rb, saa, sab, sbb);
    exc_r[i] = epsilon;
    if constexpr (Policy == SpinDensityPolicy::PositivePart)
    {
        // Mask local derivatives only. Both fluxes use the raw gradients.
        vxc_a[i] = rho_a[i] > 0 ? va : 0.;
        vxc_b[i] = rho_b[i] > 0 ? vb : 0.;
    }
    else
    {
        vxc_a[i] = va;
        vxc_b[i] = vb;
    }
    const double caa = 2.0 * v_aa;
    const double cbb = 2.0 * v_bb;
    const double cab = v_ab;
    gax[i] = caa * gax_i + cab * gbx_i;
    gay[i] = caa * gay_i + cab * gby_i;
    gaz[i] = caa * gaz_i + cab * gbz_i;
    gbx[i] = cbb * gbx_i + cab * gax_i;
    gby[i] = cbb * gby_i + cab * gay_i;
    gbz[i] = cbb * gbz_i + cab * gaz_i;
}

struct PbeSpinGrid
{
    const double *a, *b;
    double *ax, *ay, *az, *bx, *by, *bz, *va, *vb, *energy;
    int nr;
    cudaStream_t stream;
    SpinDensityPolicy policy;

    template <class Pbe>
    void launch(Pbe pbe) const
    {
        constexpr int block = ATV::cuda::kDefaultBlock;
        const auto run = [&]<SpinDensityPolicy Policy> {
            xc_pbe_spin_kernel<Policy><<<ATV::cuda::grid_size(nr, block), block, 0, stream>>>(
                a, b, ax, ay, az, bx, by, bz, va, vb, energy, nr, pbe);
        };
        if (policy == SpinDensityPolicy::PositivePart)
        {
            run.template operator()<SpinDensityPolicy::PositivePart>();
        }
        else if (policy == SpinDensityPolicy::RawFunctional)
        {
            run.template operator()<SpinDensityPolicy::RawFunctional>();
        }
        else
        {
            throw std::invalid_argument("xc_pbe_spin_grid: unsupported density policy");
        }
    }
    void launch_low_density() const;
};
} // namespace ATV::cuda::xc::internal
