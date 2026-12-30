/// @file src/cpu/gpw/internal/mt_poisson.cpp
/// @brief Martyna–Tuckerman isolated Poisson kernel and cached FFT application.
///
/// Martyna & Tuckerman, J. Chem. Phys. 110, 2810 (1999).
///
/// Fourier transform erf(alpha*r)/r on an auxiliary grid, then add the
/// analytic short-range complement. No spherical interaction cutoff is used.

#include "atomiverse/cpu/gpw/internal/mt_poisson.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/fft_cache.h"

#include <omp.h>

namespace ATV::cpu::gpw
{
namespace
{

// v(G) depends only on the grid shape and the box. SCF reuses the same isolated
// grid every step; rebuild only on shape change.
struct MtKernelCache
{
    std::array<int, 3> n{};
    std::array<double, 3> L{};
    std::vector<double> f; ///< Hermitian length n0*n1*(n2/2+1)
    const std::vector<double>& on(const UniformGrid& grid)
    {
        if (!std::ranges::equal(n, grid.n) || !std::ranges::equal(L, grid.L))
        {
            f = mt_kernel(grid);
            std::ranges::copy(grid.n, n.begin());
            std::ranges::copy(grid.L, L.begin());
        }
        return f;
    }
};

MtKernelCache& mt_kernel_cache()
{
    thread_local MtKernelCache cache;
    return cache;
}

} // namespace

std::vector<double> mt_kernel(const UniformGrid& grid)
{
    const int a = grid.n[0];
    const int b = grid.n[1];
    const int c = grid.n[2];
    const double l0 = grid.L[0];
    const double l1 = grid.L[1];
    const double l2 = grid.L[2];
    const int n2c = c / 2 + 1;
    const long nc = static_cast<long>(a) * b * n2c;
    std::vector<double> f(static_cast<std::size_t>(nc));
    // alpha*min(L)=7. Sample the smooth long-range part at a finer cutoff,
    // then retain the original reciprocal-space modes.
    const double alpha = 7.0 / std::min({l0, l1, l2});
    const double alpha2 = alpha * alpha;
    const int aa = 2 * a;
    const int bb = 2 * b;
    const int cc = 2 * c;
    const int cc2 = cc / 2 + 1;
    auto& auxiliary = R2cFft::for_shape(aa, bb, cc);
    double* values = auxiliary.r();
    const double volume = l0 * l1 * l2;
    const double dv = volume / (static_cast<double>(aa) * bb * cc);
#pragma omp parallel for schedule(static) collapse(2)
    for (int i = 0; i < aa; ++i)
    {
        for (int j = 0; j < bb; ++j)
        {
            const double x = std::min(i, aa - i) * l0 / aa;
            const double y = std::min(j, bb - j) * l1 / bb;
            for (int k = 0; k < cc; ++k)
            {
                const double z = std::min(k, cc - k) * l2 / cc;
                const double r = std::sqrt(x * x + y * y + z * z);
                values[(static_cast<long>(i) * bb + j) * cc + k] =
                    r > 0 ? std::erf(alpha * r) / r : 2 * alpha / std::sqrt(M_PI);
            }
        }
    }
    auxiliary.execute_r2c();
    const fftw_complex* transformed = auxiliary.c();
#pragma omp parallel for schedule(static) collapse(2)
    for (int i = 0; i < a; ++i)
    {
        for (int j = 0; j < b; ++j)
        {
            const int mi = i <= a / 2 ? i : i - a;
            const int mj = j <= b / 2 ? j : j - b;
            const int ai = mi < 0 ? aa + mi : mi;
            const int aj = mj < 0 ? bb + mj : mj;
            const double gx = 2 * M_PI * mi / l0;
            const double gy = 2 * M_PI * mj / l1;
            for (int k = 0; k < n2c; ++k)
            {
                const double gz = 2 * M_PI * k / l2;
                const double g2 = gx * gx + gy * gy + gz * gz;
                const double complement = g2 > 0 ? -4 * M_PI / g2 * std::expm1(-g2 / (4 * alpha2)) : M_PI / alpha2;
                const long idx = (static_cast<long>(i) * b + j) * n2c + k;
                const long aux = (static_cast<long>(ai) * bb + aj) * cc2 + k;
                f[static_cast<std::size_t>(idx)] = transformed[aux][0] * dv + complement;
            }
        }
    }
    return f;
}

PoissonResult solve_poisson_mt(const UniformGrid& grid, const std::vector<double>& rho_r)
{
    const int n0 = grid.n[0];
    const int n1 = grid.n[1];
    const int n2 = grid.n[2];
    const long ntot = static_cast<long>(n0) * n1 * n2;
    const int n2c = n2 / 2 + 1;
    const long nc = static_cast<long>(n0) * n1 * n2c;

    const double* fker = mt_kernel_cache().on(grid).data();

    R2cFft& fft = R2cFft::for_shape(n0, n1, n2);
    double* rbuf = fft.r();
    fftw_complex* cbuf = fft.c();

#pragma omp parallel for schedule(static) if (ntot > 4096)
    for (long i = 0; i < ntot; ++i)
        rbuf[i] = rho_r[static_cast<std::size_t>(i)];

    fft.execute_r2c(); // rbuf -> cbuf (= rho_hat)

    // Apply the cached Martyna–Tuckerman kernel.
#pragma omp parallel for schedule(static) if (nc > 4096)
    for (long idx = 0; idx < nc; ++idx)
    {
        const double f = fker[static_cast<std::size_t>(idx)];
        cbuf[idx][0] *= f;
        cbuf[idx][1] *= f;
    }

    fft.execute_c2r(); // cbuf -> rbuf (= N * V(r))

    PoissonResult out;
    out.v_r.resize(static_cast<std::size_t>(ntot));
    const double inv_n = 1.0 / static_cast<double>(ntot);
#pragma omp parallel for schedule(static) if (ntot > 4096)
    for (long i = 0; i < ntot; ++i)
        out.v_r[static_cast<std::size_t>(i)] = rbuf[i] * inv_n;

    // Hartree energy 0.5 Σ w ρ V — fixed chunk fold (thread-reproducible).
    const double w = grid.weight();
    constexpr long kEChunks = 256;
    const device::ChunkedRange range(ntot, kEChunks);
    std::vector<double> part(static_cast<std::size_t>(range.chunks()), 0.0);
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < range.chunks(); ++c)
    {
        double s = 0.0;
        for (long i = range.begin(c); i < range.end(c); ++i)
            s += rho_r[static_cast<std::size_t>(i)] * out.v_r[static_cast<std::size_t>(i)];
        part[static_cast<std::size_t>(c)] = s;
    }
    double e = 0.0;
    for (double p : part)
        e += p;
    out.e_hartree = 0.5 * w * e;

    return out;
}

} // namespace ATV::cpu::gpw
