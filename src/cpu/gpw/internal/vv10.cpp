/// @file cpu/gpw/internal/vv10.cpp
/// @brief Vydrov and Van Voorhis, JCP 133, 244103 (2010), doi:10.1063/1.3521275.
///
/// For D = |r-r'-T|², x = κ + ωD, y = κ' + ω'D the pair kernel is
/// -3/[2xy(x+y)]. Interpolate D^(3/2)/[xy(x+y)] locally in log D. The
/// scaling bounds both logarithmic tail slopes by 3/2. Fold the cardinal
/// weights divided by D^(3/2) into even periodic stencils, including every
/// image of the inner mesh. The zero-distance term is evaluated exactly.
///
/// At each node use 1/(x+y) = 2a/[(x+a)(y+a)] + R(x)R(y)/(x+y),
/// R(x) = (x-a)/(x+a). Each positive pivot gives one convolution of
/// θ = n sqrt(2a) Π_previous R(x) / [x(x+a)]. The relative residual is
/// exactly Π R(x)R(y). Differentiate the recurrence, including at x=a.
/// The pair energy is -3w²/4 Σ θᵀ(S*θ), so the derivative uses the same
/// convolution with twice the coefficient. Cost for N samples, L nodes,
/// K pivots is O(L K N log N) per density and O(L N) cached spectra.
#include "atomiverse/cpu/gpw/internal/vv10.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <vector>

#include "atomiverse/cpu/gpw/internal/fft_cache.h"
#include "atomiverse/cpu/gpw/internal/grid_fft.h"

namespace ATV::cpu::gpw::internal
{
namespace
{
constexpr double kB = 5.9;
constexpr double kC = 0.0093;
constexpr double kPi = std::numbers::pi;
constexpr int kImages = 8;
constexpr int kOrder = 14;
constexpr double kSpacing = 0.32;
constexpr double kPivotSpacing = 0.55;

struct Stencils
{
    UniformGrid cell;
    std::vector<double> distance2;
    std::vector<std::vector<double>> spectrum;

    explicit Stencils(const UniformGrid& grid) : cell(grid)
    {
        // One octant suffices. Center the symmetric image cube on the
        // nearest displacement so cyclic shifts leave the sum invariant.
        std::array<int, 3> extent{};
        std::array<double, 3> step{};
        double largest = 0;
        for (int d = 0; d < 3; ++d)
        {
            extent[d] = grid.n[d] / 2 + 1;
            step[d] = grid.L[d] / grid.n[d];
            largest += grid.L[d] * grid.L[d];
        }
        const double smallest = *std::ranges::min_element(step);
        const int first = static_cast<int>(std::floor(2 * std::log(smallest) / kSpacing)) - kOrder / 2;
        const int last =
            static_cast<int>(std::ceil(std::log(largest * (kImages + 1) * (kImages + 1)) / kSpacing)) + kOrder / 2;
        for (int l = first; l <= last; ++l)
            distance2.push_back(std::exp(kSpacing * l));
        const auto count = distance2.size();
        const long octant = static_cast<long>(extent[0]) * extent[1] * extent[2];
        std::vector<double> weights(octant * count);
        // Denominators of the equally spaced Lagrange cardinal polynomials.
        std::array<double, kOrder> inverse{};
        for (int l = 0; l < kOrder; ++l)
        {
            inverse[l] = 1;
            for (int j = 0; j < kOrder; ++j)
            {
                if (j != l)
                    inverse[l] /= l - j;
            }
        }
#pragma omp parallel for schedule(static)
        for (long p = 0; p < octant; ++p)
        {
            const long ix = p / extent[2] / extent[1];
            const double rx = step[0] * static_cast<double>(ix);
            const double ry = step[1] * static_cast<double>(p / extent[2] % extent[1]);
            const double rz = step[2] * static_cast<double>(p % extent[2]);
            for (int i = -kImages; i <= kImages; ++i)
            {
                const double x = rx + i * grid.L[0];
                for (int j = -kImages; j <= kImages; ++j)
                {
                    const double y = ry + j * grid.L[1];
                    for (int k = -kImages; k <= kImages; ++k)
                    {
                        const double z = rz + k * grid.L[2];
                        const double d = x * x + y * y + z * z;
                        if (d == 0)
                            continue;
                        const double t = std::log(d) / kSpacing;
                        const int left = static_cast<int>(std::floor(t)) - kOrder / 2 + 1;
                        const double u = t - left;
                        std::array<double, kOrder> prefix{};
                        prefix[0] = 1 / (d * std::sqrt(d));
                        for (int l = 1; l < kOrder; ++l)
                            prefix[l] = prefix[l - 1] * (u - (l - 1));
                        double suffix = 1;
                        for (int l = kOrder - 1; l >= 0; --l)
                        {
                            weights[p * count + (left - first + l)] += inverse[l] * prefix[l] * suffix;
                            suffix *= u - l;
                        }
                    }
                }
            }
        }
        auto& fft = R2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]);
        std::vector<long> folded(grid.npts());
        for (long p = 0; p < grid.npts(); ++p)
        {
            long index = p;
            long stride = 1;
            for (int d = 2; d >= 0; --d)
            {
                const long i = index % grid.n[d];
                folded[p] += stride * std::min(i, grid.n[d] - i);
                stride *= extent[d];
                index /= grid.n[d];
            }
        }
        for (std::size_t l = 0; l < count; ++l)
        {
            const double scale = distance2[l] * std::sqrt(distance2[l]) / static_cast<double>(grid.npts());
            for (long p = 0; p < grid.npts(); ++p)
                fft.r()[p] = scale * weights[folded[p] * count + l];
            fft.execute_r2c();
            auto& s = spectrum.emplace_back(fft.ncplx());
            for (long k = 0; k < fft.ncplx(); ++k)
                s[k] = fft.c()[k][0];
        }
    }
};

struct Site
{
    long index;
    double n, kappa, omega, n_domega_dn, n_domega_ds;
};

struct Partial
{
    double value = 0; // θ times its convolution
    double slope = 0; // dθ/dx times its convolution
};

struct Sum
{
    double energy = 0;
    std::vector<double> dn, ds;
};

/// Accumulate every kGroups-th distance node in a private reduction.
constexpr int kGroups = 16;
void convolve_group(const Stencils& mesh, const std::vector<Site>& sites, bool potential, int group, Sum& sum)
{
    const auto& grid = mesh.cell;
    if (potential)
    {
        sum.dn.resize(sites.size());
        sum.ds.resize(sites.size());
    }
    auto& fft = R2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]);
    std::vector<double> x(sites.size());
    std::vector<double> product(sites.size());
    std::vector<double> derivative(sites.size());
    std::vector<double> theta(sites.size());
    std::vector<double> slope(sites.size());
    std::vector<Partial> partial(sites.size());
    for (std::size_t l = group; l < mesh.distance2.size(); l += kGroups)
    {
        const double d = mesh.distance2[l];
        for (std::size_t i = 0; i < sites.size(); ++i)
        {
            x[i] = sites[i].kappa + d * sites[i].omega;
            product[i] = 1 / x[i];
            derivative[i] = -product[i] * product[i];
            partial[i] = {};
        }
        // Logarithmic pivots extend past the valence range at each D.
        // No clipping of x or of the gradient in low-density tails.
        const double first = 0.1 + 0.00003 * d;
        const auto rank = static_cast<int>(std::ceil(std::log((300 + 200 * d) / first) / kPivotSpacing));
        for (int pivot = 0; pivot < rank; ++pivot)
        {
            const double a = first * std::exp(kPivotSpacing * pivot);
            const double scale = std::sqrt(2 * a);
            std::fill_n(fft.r(), grid.npts(), 0.);
            for (std::size_t i = 0; i < sites.size(); ++i)
            {
                const double inv = 1 / (x[i] + a);
                const double factor = (x[i] - a) * inv;
                theta[i] = scale * product[i] * inv;
                if (potential)
                {
                    slope[i] = (scale * derivative[i] - theta[i]) * inv;
                    derivative[i] = derivative[i] * factor + product[i] * (2 * a * inv * inv);
                }
                product[i] *= factor;
                fft.r()[sites[i].index] = sites[i].n * theta[i];
            }
            fft.execute_r2c();
            const auto& kernel = mesh.spectrum[l];
            for (long k = 0; k < fft.ncplx(); ++k)
            {
                fft.c()[k][0] *= kernel[k];
                fft.c()[k][1] *= kernel[k];
            }
            fft.execute_c2r();
            for (std::size_t i = 0; i < sites.size(); ++i)
            {
                const double conv = fft.r()[sites[i].index];
                // Specify rounding in both demand modes, even when the
                // compiler can fuse the value and slope into one vector.
                partial[i].value = std::fma(theta[i], conv, partial[i].value);
                if (potential)
                    partial[i].slope += slope[i] * conv;
            }
        }
        for (std::size_t i = 0; i < sites.size(); ++i)
        {
            const auto& site = sites[i];
            sum.energy = std::fma(site.n, partial[i].value, sum.energy);
            if (potential)
            {
                sum.dn[i] += partial[i].value + partial[i].slope * (site.kappa / 6 + d * site.n_domega_dn);
                sum.ds[i] += partial[i].slope * d * site.n_domega_ds;
            }
        }
    }
}
} // namespace

NonlocalVdwOnGrid vv10(const UniformGrid& grid, const std::vector<double>& rho,
                       const std::array<std::vector<double>, 3>& grad, bool potential)
{
    std::vector<Site> sites;
    for (long i = 0; i < grid.npts(); ++i)
    {
        const double n = rho[i];
        if (n < 1e-8)
            continue;
        const double sigma = grad[0][i] * grad[0][i] + grad[1][i] * grad[1][i] + grad[2][i] * grad[2][i];
        const double ratio = sigma / (n * n);
        const double gap = kC * ratio * ratio;
        const double omega = std::sqrt(4 * kPi * n / 3 + gap);
        sites.push_back({i, n, 1.5 * kPi * kB * std::pow(n / (9 * kPi), 1. / 6), omega,
                         (2 * kPi * n / 3 - 2 * gap) / omega, kC * ratio / (n * omega)});
    }
    NonlocalVdwOnGrid result;
    if (potential)
        result.v_r.resize(rho.size());
    if (sites.empty())
        return result;

    thread_local std::optional<Stencils> cache;
    if (!cache || !std::ranges::equal(cache->cell.n, grid.n) || !std::ranges::equal(cache->cell.L, grid.L))
        cache.emplace(grid);
    const auto& mesh = *cache;
    const double w = grid.weight();
    const double beta = std::pow(3 / (kB * kB), 0.75) / 32;
    // Fixed groups give identical arithmetic at every OpenMP width.
    std::array<Sum, kGroups> sums;
#pragma omp parallel for schedule(static)
    for (int group = 0; group < kGroups; ++group)
    {
        convolve_group(mesh, sites, potential, group, sums[group]);
    }
    for (const auto& sum : sums)
        result.energy -= 0.75 * w * w * sum.energy;
    std::array<std::vector<double>, 3> flux;
    if (potential)
    {
        for (auto& f : flux)
            f.resize(rho.size());
    }
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        const auto& site = sites[i];
        // Self energy scales as n²/κ³ ∝ n^(3/2).
        const double self = -0.375 * w * site.n / (site.kappa * site.kappa * site.kappa);
        result.energy = std::fma(w * site.n, beta + self, result.energy);
        if (!potential)
            continue;
        double dn = 0;
        double ds = 0;
        for (const auto& sum : sums)
        {
            dn += sum.dn[i];
            ds += sum.ds[i];
        }
        result.v_r[site.index] = beta + 1.5 * self - 1.5 * w * dn;
        for (int d = 0; d < 3; ++d)
            flux[d][site.index] = -3 * w * ds * grad[d][site.index];
    }
    if (potential)
    {
        const auto div = divergence(grid, flux);
        for (std::size_t i = 0; i < rho.size(); ++i)
            result.v_r[i] -= div[i];
    }
    return result;
}
} // namespace ATV::cpu::gpw::internal
