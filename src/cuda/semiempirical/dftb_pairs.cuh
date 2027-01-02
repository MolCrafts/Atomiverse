/// @brief Two-centre Slater-Koster matrices and their bond gradients.
#pragma once
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_sk_tables.h"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/internal/open_positions.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <type_traits>
#include <vector>

namespace ATV::cuda::semiempirical::internal::sk
{
using namespace cpu::semiempirical::basis_data;
struct Site
{
    int z, first, count;
    double valence, s, p, hubbard = 0;
};
struct Table
{
    int offset, grid, splines;
    double step, cut, a, b, c;
};
struct Bond
{
    double f[3];
};

// Neville interpolation with the same correction order as MioSkTable.
// Fixed lane-local storage replaces its three heap vectors.
__device__ inline double interpolate(const double* y, int end, double step, double x)
{
    double d[8];
    double c[8];
    double t[8];
    for (int i = 0; i < 8; i++)
    {
        // Round each knot before subtracting the radius. A fused
        // multiply-subtract here perturbs the radial difference by 1/h.
        t[i] = __dmul_rn(end - 7 + i, step);
        c[i] = d[i] = y[end - 8 + i];
    }
    int j = min(8, max(1, static_cast<int>(ceil((x - t[0]) / (t[1] - t[0]))))) - 1;
    double result = c[j];
    for (int m = 1; m < 8; m++)
    {
        for (int i = 0; i < 8 - m; i++)
        {
            double q = (c[i + 1] - d[i]) / (t[i] - t[i + m]);
            c[i] = __dmul_rn(t[i] - x, q);
            d[i] = __dmul_rn(t[i + m] - x, q);
        }
        result += 2 * j < 8 - m ? c[j] : d[--j];
    }
    return result;
}

__device__ inline double radial(Table t, const double* y, double r)
{
    double x = __dmul_rn(r, units::kAngstromInBohr);
    double last = __dmul_rn(t.grid, t.step);
    double cut = last + kMioSk_distFudge_Bohr;
    if (x >= cut)
        return 0;
    int i = static_cast<int>(x / t.step);
    if (i < t.grid)
        return interpolate(y, min(t.grid, max(8, i + 4)), t.step, x);
    constexpr double h = 1e-5;
    double a = interpolate(y, t.grid, t.step, last - h);
    double b = interpolate(y, t.grid, t.step, last + h);
    double v = y[t.grid - 1];
    double u = (cut - x) / kMioSk_distFudge_Bohr;
    double first = (a - b) / (2 * h) * kMioSk_distFudge_Bohr;
    double second = (b + a - 2 * v) / (h * h) * kMioSk_distFudge_Bohr * kMioSk_distFudge_Bohr;
    return u * u * u *
           ((10 * v - 4 * first + 0.5 * second) +
            u * ((-15 * v + 7 * first - second) + u * (6 * v - 3 * first + 0.5 * second)));
}

// Repulsive knots and cubic/quintic coefficients follow the eight grids.
__device__ inline double repulsion(Table t, const double* data, double x, bool derivative)
{
    if (x >= t.cut)
        return 0;
    const auto* start = data + t.offset + 8 * t.grid;
    double value = 0.0;
    if (x < start[0])
    {
        double e = exp(t.b - t.a * x);
        value = derivative ? -t.a * e : e + t.c;
    }
    else
    {
        int lo = 0;
        int hi = t.splines;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) / 2;
            if (start[mid] <= x)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }
        const auto* c = start + t.splines + 4 * lo;
        value = 0;
        for (int k = lo + 1 == t.splines ? 5 : 3; k >= static_cast<int>(derivative); --k)
            value = value * (x - start[lo]) + c[k] * (derivative ? k : 1);
    }
    return value * units::kHartreeInEv * (derivative ? units::kAngstromInBohr : 1);
}

// One warp per unordered bond. Ten lanes interpolate H,S (ss,sp,ppσ,ppπ,ps).
// Sixteen lanes own the AO products. Replaying with P,W contracts the gradient
// immediately, without storing any derivative matrices.
template <bool Gradient, class Rows>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a pair of atoms
__device__ inline void bond(Frame::Atoms atoms, Box box, int a, int b, int id, const Site* sites, const Table* tables,
                            const double* data, int n, double* h, double* s, double* terms, Bond* bonds, int* error,
                            Rows rows, unsigned char* needed)
{
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    Site A = sites[a];
    Site B = sites[b];
    const auto& cell = box.current();
    auto position = [&](int i) {
        if constexpr (std::is_null_pointer_v<Rows>)
        {
            return double3{load_position(atoms.x, atoms.x_corr, i), load_position(atoms.y, atoms.y_corr, i),
                           load_position(atoms.z, atoms.z_corr, i)};
        }
        else
        {
            return rows.position(atoms, cell, i);
        }
    };
    auto ra = position(a);
    auto rb = position(b);
    double dx = rb.x - ra.x;
    double dy = rb.y - ra.y;
    double dz = rb.z - ra.z;
    double r = 0;
    if constexpr (std::is_null_pointer_v<Rows>)
    {
        cell.min_image(dx, dy, dz);
        // Match CPU DFTB0 rounding before differencing the radial interpolant.
        r = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
    }
    else
    {
        r = sqrt(dx * dx + dy * dy + dz * dz);
    }
    if (!(r > 1e-12) || !isfinite(r))
    {
        if (!lane)
            atomicExch(error, 1);
        return;
    }
    double inv = 1.0 / r;
    double r_bohr = r * units::kAngstromInBohr;
    double coulomb = 0;
    if constexpr (!std::is_null_pointer_v<Rows>)
    {
        if (!lane)
            coulomb = rows.template coulomb<Gradient>(a, b, A.hubbard, B.hubbard, r);
        if (rows.threeob)
        {
            // The 3ob tables use positions in Bohr. Round each position
            // before subtraction, as in the molecular 3ob matrix assembly.
            // Even a one-ulp shift changes the interpolated radial slopes.
            auto bohr = [](double x) { return fma(x, units::kAngstromInBohr, 0.); };
            dx = bohr(rb.x) - bohr(ra.x);
            dy = bohr(rb.y) - bohr(ra.y);
            dz = bohr(rb.z) - bohr(ra.z);
            r_bohr = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
            inv = 1.0 / r_bohr;
            r = r_bohr * units::kBohrInAngstrom;
        }
    }
    double u[] = {dx * inv, dy * inv, dz * inv};
    Table t = tables[9 * A.z + B.z];
    double rep = lane == 0 ? repulsion(t, data, r_bohr, Gradient) + coulomb : 0;
    if (!Gradient && !lane)
        terms[id] = rep;
    __shared__ double channel[4][20];
    double* v = channel[warp];
    // Rotate the 3ob Hamiltonian in its native Hartree before converting
    // the matrix block to eV, as in the molecular CPU assembly.
    bool mio = true;
    if constexpr (!std::is_null_pointer_v<Rows>)
        mio = !rows.threeob;
    if (lane < 10)
    {
        int k = lane % 5;
        Table row = k == 4 ? tables[9 * B.z + A.z] : t;
        const auto* grid = data + row.offset + ((lane / 5) * 4 + (k == 4 ? 1 : k)) * row.grid;
        double scale = lane < 5 ? units::kHartreeInEv : 1;
        if constexpr (!std::is_null_pointer_v<Rows>)
        {
            if (!mio)
            {
                double slope = 0;
                v[lane] = (Gradient ? scale : 1.) * rows.sample(row, grid, r_bohr, slope);
                v[10 + lane] = scale * slope;
            }
        }
        if (mio)
        {
            v[lane] = scale * radial(row, grid, r);
            if (Gradient)
            {
                constexpr double step = 1e-5;
                v[10 + lane] =
                    scale * ((radial(row, grid, r + step) - radial(row, grid, fmax(r - step, 1e-8))) / (2 * step));
            }
        }
    }
    warp::sync();
    int i = lane % 4;
    int j = lane / 4;
    double f[3] = {};
    if (i < A.count && j < B.count && r <= (t.grid * t.step + kMioSk_distFudge_Bohr) * units::kBohrInAngstrom)
    {
        int ij = A.first + i + (B.first + j) * n;
        int ji = B.first + j + (A.first + i) * n;
        int p = max(i - 1, 0);
        int q = max(j - 1, 0);
        int k = i ? (j ? 2 : 4) : (j ? 1 : 0);
        double w = i ? (j ? u[p] * u[q] : -u[p]) : (j ? u[q] : 1);
        double pi = k == 2 ? static_cast<double>(i == j) - w : 0;
        if (!Gradient)
        {
            // DFTB0 contracts only interacting blocks. An angular zero
            // can have a nonzero derivative, so keep the entire block.
            if constexpr (std::is_null_pointer_v<Rows>)
                needed[ij] = 1;
            double h0 = w * (v[k] - (k == 2 ? v[3] : 0)) + (k == 2 && i == j ? v[3] : 0);
            h[ij] = h[ji] = mio ? h0 : h0 * units::kHartreeInEv;
            s[ij] = s[ji] = w * (v[k + 5] - (k == 2 ? v[8] : 0)) + (k == 2 && i == j ? v[8] : 0);
        }
        else
        {
            double P = h[ij];
            double W = s[ij];
            if constexpr (!std::is_null_pointer_v<Rows>)
                W -= 0.5 * (rows.potential[a] + rows.potential[b]) * P;
            double radialPart = P * (w * v[k + 10] + pi * v[13]) - W * (w * v[k + 15] + pi * v[18]);
            double angular = P * (v[k] - (k == 2 ? v[3] : 0)) - W * (v[k + 5] - (k == 2 ? v[8] : 0));
            for (int l = 0; l < 3; l++)
            {
                double dp = ((p == l) - u[p] * u[l]) / r;
                double dq = ((q == l) - u[q] * u[l]) / r;
                double dw = i ? (j ? dp * u[q] + u[p] * dq : -dp) : (j ? dq : 0);
                f[l] = 2 * (radialPart * u[l] + angular * dw);
            }
        }
    }
    if (Gradient)
    {
        using Reduce = cub::WarpReduce<double, warp::kSubgroupSize>;
        __shared__ Reduce::TempStorage temp[4];
        for (int l = 0; l < 3; l++)
        {
            double sum = Reduce(temp[warp]).Sum(f[l]);
            if (!lane)
                bonds[id].f[l] = sum + rep * u[l];
            warp::sync();
        }
    }
}

template <bool Gradient, class Rows>
__global__ void pairs(Frame::Atoms atoms, Box box, int count, const Site* sites, const Table* tables,
                      const double* data, int n, double* h, double* s, double* terms, Bond* bonds, int* error,
                      Rows rows)
{
    const int id = blockIdx.x * 4 + threadIdx.x / 32;
    if (id >= count * count)
        return;
    const int a = id / count;
    const int b = rows.partner(a, id % count);
    if (a < b)
        bond<Gradient>(atoms, box, a, b, a * count + b, sites, tables, data, n, h, s, terms, bonds, error, rows,
                       nullptr);
}

static __global__ void diagonal(Frame::Atoms atoms, int count, const Site* sites, int n, double* h, double* s,
                                int* error)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= count)
        return;
    Site site = sites[a];
    if (site.z != atoms.atomic_number[a] || !isfinite(atoms.x[a]) || !isfinite(atoms.y[a]) || !isfinite(atoms.z[a]))
        atomicExch(error, 1);
    for (int i = 0; i < site.count; i++)
    {
        int index = (site.first + i) * (n + 1);
        h[index] = i ? site.p : site.s;
        s[index] = 1;
    }
}

inline void pack_mio(std::vector<Table>& index, std::vector<double>& packed)
{
    for (const auto& t : kMioSkPairs)
    {
        index[t.za * 9 + t.zb] = {static_cast<int>(packed.size()),
                                  static_cast<int>(t.n_grid),
                                  static_cast<int>(t.n_spline),
                                  t.grid_dist_bohr,
                                  t.rep_cutoff_bohr,
                                  t.exp_coeffs[0],
                                  t.exp_coeffs[1],
                                  t.exp_coeffs[2]};
        for (const auto* channel : {t.H_sss, t.H_sps, t.H_pps, t.H_ppp, t.S_sss, t.S_sps, t.S_pps, t.S_ppp})
            packed.insert(packed.end(), channel, channel + t.n_grid);
        packed.insert(packed.end(), t.x_start_bohr, t.x_start_bohr + t.n_spline);
        packed.insert(packed.end(), t.sp_coeffs, t.sp_coeffs + 4 * (t.n_spline - 1));
        packed.insert(packed.end(), t.sp_last_coeffs, t.sp_last_coeffs + 6);
    }
}
} // namespace ATV::cuda::semiempirical::internal::sk
