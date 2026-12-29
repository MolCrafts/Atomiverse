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
#include <ranges>
#include <utility>
#include <vector>

#include "atomiverse/cpu/device/team.h"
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

} // namespace

Vv10::Vv10(const UniformGrid& grid) : grid_(grid)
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
        distance2_.push_back(std::exp(kSpacing * l));
    const auto count = distance2_.size();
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
    // Keep the group indices even when no displacement uses a padded node.
    spectrum_.resize(count);
    const auto offsets = std::views::iota(0L, octant);
    for (std::size_t l = 0; l < count; ++l)
    {
        if (std::ranges::all_of(offsets, [&](long p) { return weights[p * count + l] == 0.; }))
            continue;
        const double scale = distance2_[l] * std::sqrt(distance2_[l]) / static_cast<double>(grid.npts());
        for (long p = 0; p < grid.npts(); ++p)
            fft.r()[p] = scale * weights[folded[p] * count + l];
        fft.execute_r2c();
        auto& s = spectrum_[l];
        s.resize(fft.ncplx());
        for (long k = 0; k < fft.ncplx(); ++k)
            s[k] = fft.c()[k][0];
    }

    fft.ensure_backward_plan();
    fft.ensure_many_plans();
    fft.r2();
    fft.c2();
    const auto size = static_cast<std::size_t>(grid.npts());
    sites_.reserve(size);
    for (auto& f : grad_)
        f.resize(size);
    for (auto& f : flux_)
        f.resize(size);
    div_.resize(size);
    for (auto& sum : sums_)
    {
        sum.dn.resize(size);
        sum.ds.resize(size);
    }
    workers_.resize(std::min(device::max_team(), kGroups));
    for (auto& worker : workers_)
    {
        worker.real.resize(size);
        worker.spectral.resize(fft.ncplx());
        worker.x.resize(size);
        worker.product.resize(size);
        worker.derivative.resize(size);
        worker.theta.resize(size);
        worker.slope.resize(size);
        worker.partial.resize(size);
    }
}

void Vv10::convolve_group(int group, Worker& worker, R2cFft& fft, bool potential)
{
    auto& [real, spectral, x, product, derivative, theta, slope, partial] = worker;
    auto& sum = sums_[group];
    sum.energy = 0;
    if (potential)
    {
        std::fill_n(sum.dn.begin(), sites_.size(), 0.);
        std::fill_n(sum.ds.begin(), sites_.size(), 0.);
    }
    for (std::size_t l = group; l < distance2_.size(); l += kGroups)
    {
        const auto& kernel = spectrum_[l];
        if (kernel.empty())
            continue;
        const double d = distance2_[l];
        for (std::size_t i = 0; i < sites_.size(); ++i)
        {
            x[i] = sites_[i].kappa + d * sites_[i].omega;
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
            std::fill_n(real.data(), grid_.npts(), 0.);
            for (std::size_t i = 0; i < sites_.size(); ++i)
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
                real.data()[sites_[i].index] = sites_[i].n * theta[i];
            }
            fft.execute_r2c(real.data(), spectral.data());
            for (long k = 0; k < fft.ncplx(); ++k)
            {
                spectral.data()[k][0] *= kernel[k];
                spectral.data()[k][1] *= kernel[k];
            }
            fft.execute_c2r(spectral.data(), real.data());
            for (std::size_t i = 0; i < sites_.size(); ++i)
            {
                const double conv = real.data()[sites_[i].index];
                // Specify rounding in both demand modes, even when the
                // compiler can fuse the value and slope into one vector.
                partial[i].value = std::fma(theta[i], conv, partial[i].value);
                if (potential)
                    partial[i].slope += slope[i] * conv;
            }
        }
        for (std::size_t i = 0; i < sites_.size(); ++i)
        {
            const auto& site = sites_[i];
            sum.energy = std::fma(site.n, partial[i].value, sum.energy);
            if (potential)
            {
                sum.dn[i] += partial[i].value + partial[i].slope * (site.kappa / 6 + d * site.n_domega_dn);
                sum.ds[i] += partial[i].slope * d * site.n_domega_ds;
            }
        }
    }
}

void Vv10::evaluate(const std::vector<double>& rho, bool potential, NonlocalVdwOnGrid& result)
{
    const auto& grid = grid_;
    grad_ = gradient(grid, rho, std::move(grad_));
    sites_.clear();
    for (long i = 0; i < grid.npts(); ++i)
    {
        const double n = rho[i];
        if (n < 1e-8)
            continue;
        const double sigma = grad_[0][i] * grad_[0][i] + grad_[1][i] * grad_[1][i] + grad_[2][i] * grad_[2][i];
        const double ratio = sigma / (n * n);
        const double gap = kC * ratio * ratio;
        const double omega = std::sqrt(4 * kPi * n / 3 + gap);
        sites_.push_back({i, n, 1.5 * kPi * kB * std::pow(n / (9 * kPi), 1. / 6), omega,
                          (2 * kPi * n / 3 - 2 * gap) / omega, kC * ratio / (n * omega)});
    }
    result.energy = 0;
    result.v_r.assign(potential ? rho.size() : 0, 0.);
    if (sites_.empty())
        return;
    auto& fft = R2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]);
    const double w = grid.weight();
    const double beta = std::pow(3 / (kB * kB), 0.75) / 32;
    const int team = std::min(device::max_team(), static_cast<int>(workers_.size()));
#pragma omp parallel for schedule(static)
    for (int worker = 0; worker < team; ++worker)
    {
        for (int group = worker; group < kGroups; group += team)
            convolve_group(group, workers_[worker], fft, potential);
    }
    for (const auto& sum : sums_)
        result.energy -= 0.75 * w * w * sum.energy;
    if (potential)
    {
        for (auto& f : flux_)
            std::ranges::fill(f, 0.);
    }
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        const auto& site = sites_[i];
        // Self energy scales as n²/κ³ ∝ n^(3/2).
        const double self = -0.375 * w * site.n / (site.kappa * site.kappa * site.kappa);
        result.energy = std::fma(w * site.n, beta + self, result.energy);
        if (!potential)
            continue;
        double dn = 0;
        double ds = 0;
        for (const auto& sum : sums_)
        {
            dn += sum.dn[i];
            ds += sum.ds[i];
        }
        result.v_r[site.index] = beta + 1.5 * self - 1.5 * w * dn;
        for (int d = 0; d < 3; ++d)
            flux_[d][site.index] = -3 * w * ds * grad_[d][site.index];
    }
    if (potential)
    {
        div_ = divergence(grid, flux_, std::move(div_));
        for (std::size_t i = 0; i < rho.size(); ++i)
            result.v_r[i] -= div_[i];
    }
}
} // namespace ATV::cpu::gpw::internal
