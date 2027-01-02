/// @brief Full molecular rows from directed cluster masks, in original atom order.
#pragma once
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/semiempirical/internal/dftb_gamma.h"
#include "dftb_pairs.cuh"

namespace ATV::cuda::semiempirical::internal
{
struct MolecularRows
{
    int atoms;
    bool threeob;
    int* neighbors;
    double *gamma, *potential, *excess;

    const driver::internal::InputGeometry::Position* input;
    double scale;

    __device__ double3 position(const Frame::Atoms& atoms, const Box& cell, int i) const
    {
        if (!input)
            return cuda::internal::open_position(atoms, cell, i);
        auto shift = cuda::internal::image_offset(cell, atoms.image, i);
        const auto& r = input[i].x;
        return {r[0] * scale + shift.x, r[1] * scale + shift.y, r[2] * scale + shift.z};
    }

    __device__ int partner(int a, int k) const { return neighbors[a * atoms + k]; }

    template <bool Gradient>
    __device__ double coulomb(int a, int b, double ua, double ub, double r) const
    {
        namespace law = ATV::semiempirical::internal::dftb_gamma;
        if constexpr (Gradient)
            return excess[a] * excess[b] * law::dgamma_dr_eV(r, ua, ub);
        gamma[a * atoms + b] = gamma[b * atoms + a] = law::gamma_eV(r, ua, ub);
        return 0;
    }

    // Uniform eight-point Lagrange interpolation in Bohr. Differentiate
    // the product itself so the derivative is defined also at the knots.
    __device__ static double sample(sk::Table t, const double* grid, double x, double& slope)
    {
        double end = t.grid * t.step;
        if (x >= end + 1)
            return 0;
        int last = min(t.grid, max(8, static_cast<int>(x / t.step) + 4));
        auto value = [&](double distance) {
            double u = distance / t.step - (last - 7);
            // A constant offset contributes no slope. Interpolate the
            // differences to avoid cancelling large terms in the derivative.
            double base = grid[last - 8 + min(7, max(0, static_cast<int>(lround(u))))];
            double y = 0;
            slope = 0;
            for (int i = 0; i < 8; ++i)
            {
                double w = 1;
                double dw = 0;
                for (int j = 0; j < 8; ++j)
                {
                    if (i == j)
                        continue;
                    dw = (dw * (u - j) + w) / (i - j);
                    w *= (u - j) / (i - j);
                }
                double delta = grid[last - 8 + i] - base;
                y += w * delta;
                slope += dw * delta / t.step;
            }
            return y + base;
        };
        if (x < end)
        {
            double y = value(x);
            slope *= units::kAngstromInBohr;
            return y;
        }
        // Match value, slope and curvature to the quintic tail over one Bohr.
        constexpr double h = 1e-5;
        double l = value(end - h);
        double m = value(end);
        double u = value(end + h);
        double d = (l - u) / (2 * h);
        double dd = (l + u - 2 * m) / (h * h);
        double a = 10 * m - 4 * d + .5 * dd;
        double b = -15 * m + 7 * d - dd;
        double c = 6 * m - 3 * d + .5 * dd;
        double z = end + 1 - x;
        slope = -((5 * c * z + 4 * b) * z + 3 * a) * z * z * units::kAngstromInBohr;
        return ((c * z + b) * z + a) * z * z * z;
    }
};

// One warp compacts the directed row of a single atom. A partial
// neighbor list would silently truncate the Coulomb kernel.
static __global__ void molecular_rows(PairList list, MolecularRows rows, int* error)
{
    int slot = blockIdx.x * 4 + threadIdx.x / 32;
    int cluster = slot / 32;
    if (cluster >= list.num_clusters)
        return;
    int a = list.cl_orig_index[slot];
    if (a < 0)
        return;
    int lane = threadIdx.x % 32;
    int cursor = 0;
    for (int e = list.cl_row_ptr[cluster]; e < list.cl_row_ptr[cluster + 1]; ++e)
    {
        unsigned mask = cluster_mask_jbits(list.cl_mask, e, slot % 32);
        unsigned bit = warp::lane_bit(lane);
        if (mask & bit)
        {
            int b = list.cl_orig_index[list.cl_col_idx[e] * 32 + lane];
            rows.neighbors[a * rows.atoms + cursor + __popc(mask & (bit - 1))] = b;
        }
        cursor += __popc(mask);
    }
    if (!lane && cursor != rows.atoms - 1)
        atomicCAS(error, 0, 2);
}
} // namespace ATV::cuda::semiempirical::internal
