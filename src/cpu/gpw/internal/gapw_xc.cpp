/// @file Restricted PBE (Perdew, Burke and Ernzerhof, 1996) on a one-center grid.
#include "atomiverse/cpu/gpw/internal/gapw_xc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

#include "atomiverse/core/real_harmonics.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include "atomiverse/electronic/pbe_parameters.h"

namespace ATV::cpu::gpw::internal
{
namespace
{
using linalg::internal::gemm;
using scf::lebedev::grid_302;
constexpr int angles = std::size(grid_302);
constexpr int width = xsimd::batch<double>::size;
constexpr int stride = (angles + width - 1) / width * width;
constexpr double solid_angle = 4 * std::numbers::pi;

// Store Y and the three components of the surface gradient in a single column.
// At unit radius the normal derivative of the solid harmonic is l Y.
void sample(const RealHarmonic& harmonic, int l, double* column)
{
    for (int a = 0; a < angles; ++a)
    {
        const auto& p = grid_302[a];
        const std::array direction{p.x, p.y, p.z};
        for (const auto& term : harmonic)
        {
            const std::array powers{term.lx, term.ly, term.lz};
            const auto monomial = [&](int axis) {
                double value = term.coeff;
                for (int d = 0; d < 3; ++d)
                    value *= std::pow(direction[d], powers[d] - (axis == d));
                return value;
            };
            column[a] += monomial(-1);
            for (int d = 0; d < 3; ++d)
            {
                if (powers[d])
                    column[(d + 1) * stride + a] += powers[d] * monomial(d);
            }
        }
        for (int d = 0; d < 3; ++d)
            column[(d + 1) * stride + a] -= l * direction[d] * column[a];
    }
}
} // namespace

GapwXc::GapwXc(std::span<const std::pair<int, double>> shells, int points)
{
    if (shells.empty() || points < 2 || points > 4096)
        throw std::invalid_argument("GapwXc: supply primitive shells and 2..4096 radial points");
    struct Primitive
    {
        int l;
        int mode;
        double exponent;
    };
    std::vector<Primitive> primitives;
    int highest = 0;
    for (const auto& [l, exponent] : shells)
    {
        if (l < 0 || l > 3 || !(exponent > 0) || !std::isfinite(exponent) ||
            primitives.size() + 2 * static_cast<std::size_t>(l) + 1 > 128)
        {
            throw std::invalid_argument(
                "GapwXc: supply at most 128 s through f primitives with positive finite exponents");
        }
        highest = std::max(highest, 2 * l);
        for (int m = 0; m <= 2 * l; ++m)
            primitives.push_back({l, l * l + m, exponent});
    }
    modes_ = (highest + 1) * (highest + 1);
    angular_.resize(std::size_t{4} * stride * modes_);
    std::size_t mode = 0;
    for (int l = 0; l <= highest; ++l)
    {
        for (const auto& harmonic : real_spherical_harmonics_normalized(l))
            sample(harmonic, l, angular_.data() + 4 * stride * mode++);
    }

    // Lebedev degree 29 integrates every triple exactly (maximum degree 3+3+6).
    // Cache the angular products independently of the shell exponents.
    std::map<std::pair<int, int>, std::vector<std::pair<int, double>>> products;
    std::map<std::pair<int, double>, int> terms;
    const int count = static_cast<int>(primitives.size());
    for (int i = 0; i < count; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const auto& x = primitives[i];
            const auto& y = primitives[j];
            const int power = x.l + y.l;
            const int term =
                terms.try_emplace({power, x.exponent + y.exponent}, static_cast<int>(terms.size())).first->second;
            auto [it, inserted] = products.try_emplace(std::minmax(x.mode, y.mode));
            if (inserted)
            {
                // The triangle rule and parity leave only these product degrees.
                for (int l = std::abs(x.l - y.l); l <= power; l += 2)
                {
                    for (int k = l * l; k < (l + 1) * (l + 1); ++k)
                    {
                        const double g = gaunt(x.mode, y.mode, k);
                        if (std::abs(g) > 1e-13)
                            it->second.emplace_back(k, g);
                    }
                }
            }
            for (const auto& [k, g] : it->second)
                couplings_.push_back({pairs_, term * modes_ + k, g, i == j ? g : 2 * g});
            ++pairs_;
        }
    }
    terms_ = static_cast<int>(terms.size());
    inverse_radius_.resize(points);
    weights_.resize(points);
    radial_.resize(2 * static_cast<std::size_t>(points) * terms_);
    const double step = std::numbers::pi / (points + 1);
    for (int j = 0; j < points; ++j)
    {
        const double theta = (j + 1) * step;
        const double u = std::cos(theta);
        const double r = (1 + u) / (1 - u);
        inverse_radius_[j] = 1 / r;
        weights_[j] = solid_angle * 2 * step * std::sin(theta) * r * r / ((1 - u) * (1 - u));
        for (const auto& [key, k] : terms)
        {
            const auto [power, exponent] = key;
            const double value = std::pow(r, power) * std::exp(-exponent * r * r);
            radial_[2 * j * terms_ + k] = value;
            radial_[(2 * j + 1) * terms_ + k] = value == 0 ? 0 : value * (power / r - 2 * exponent * r);
        }
    }
}

double GapwXc::gaunt(int x, int y, int k) const
{
    double g = 0;
    for (int a = 0; a < angles; ++a)
    {
        g += grid_302[a].w * angular_[4 * stride * x + a] * angular_[4 * stride * y + a] * angular_[4 * stride * k + a];
    }
    return solid_angle * g;
}

double GapwXc::evaluate(std::span<const double> density, std::span<double> potential,
                        std::vector<double>& scratch) const
{
    if (density.size() != static_cast<std::size_t>(pairs_) || potential.size() != density.size())
        throw std::invalid_argument("GapwXc: supply matching primitive lower triangles");
    const int points = static_cast<int>(weights_.size());
    constexpr int tile = 16;
    const auto coefficients = static_cast<std::size_t>(modes_) * terms_;
    const auto pitch = static_cast<std::size_t>(stride);
    const auto columns = static_cast<std::size_t>(2 * modes_);
    scratch.resize(coefficients + columns * points + 5 * pitch * tile + pitch);
    double* c = scratch.data();
    double* moments = c + coefficients;
    double* fields = moments + columns * points;
    double* normal = fields + 4 * pitch * tile;
    double* energy = normal + pitch * tile;

    // Off-diagonals occur twice in the density, once in each returned V_ij.
    std::fill_n(c, coefficients, 0.);
    for (const auto& entry : couplings_)
        c[entry.coefficient] += entry.weight * density[entry.pair];
    // Columns alternate F_LM(r) and dF_LM/dr. The reverse pass replaces
    // them in place with the two derivatives of the integrated energy.
    gemm('N', 'N', modes_, 2 * points, terms_, 1, c, modes_, radial_.data(), terms_, 0, moments, modes_);
    // Both mu and beta scale with beta', including the correlation denominator.
    // Use the rounded PW92 fit. The flux acquires a second chain-rule factor.
    const double q = std::sqrt(0.066725 / electronic::kPbeParameters.beta);
    double sum = 0;
    for (int first = 0; first < points; first += tile)
    {
        const int n = std::min(tile, points - first);
        double* f = moments + columns * first;
        gemm('N', 'N', 4 * stride, n, modes_, 1, angular_.data(), 4 * stride, f, 2 * modes_, 0, fields, 4 * stride);
        gemm('N', 'N', stride, n, modes_, 1, angular_.data(), 4 * stride, f + modes_, 2 * modes_, 0, normal, stride);
        for (int j = 0; j < n; ++j)
        {
            double* rho = fields + 4 * pitch * j;
            double* dr = normal + pitch * j;
            double* g[3] = {rho + stride, rho + 2 * pitch, rho + 3 * pitch};
            const double inv = inverse_radius_[first + j];
            const double weight = weights_[first + j];
            std::array<double, stride> scale{};
            for (int a = 0; a < angles; ++a)
            {
                const auto& p = grid_302[a];
                if (rho[a] <= 1e-10)
                {
                    rho[a] = g[0][a] = g[1][a] = g[2][a] = 0;
                    continue;
                }
                const double x = inv * g[0][a] + p.x * dr[a];
                const double y = inv * g[1][a] + p.y * dr[a];
                const double z = inv * g[2][a] + p.z * dr[a];
                scale[a] = (x * x + y * y + z * z > 1e-20) ? q * weight * p.w : 0;
                g[0][a] = q * x;
                g[1][a] = q * y;
                g[2][a] = q * z;
            }
            // Padded angular rows are zero. The batch kernel reads all inputs
            // for a vector before writing its potential and flux in place.
            xc::restricted_pbe_batches(stride, rho, g, energy, rho, g, true);
            for (int a = 0; a < angles; ++a)
            {
                const auto& p = grid_302[a];
                sum += weight * p.w * energy[a];
                rho[a] *= weight * p.w;
                dr[a] = scale[a] * (p.x * g[0][a] + p.y * g[1][a] + p.z * g[2][a]);
                for (auto* component : g)
                    component[a] *= inv * scale[a];
            }
        }
        // Adjoint of the forward angular map: A = sum w(vY+b.grad_Omega Y/r),
        // B = sum w(b.rhat)Y. No per-primitive-pair loop over grid points.
        gemm('T', 'N', modes_, n, 4 * stride, 1, angular_.data(), 4 * stride, fields, 4 * stride, 0, f, 2 * modes_);
        gemm('T', 'N', modes_, n, stride, 1, angular_.data(), 4 * stride, normal, stride, 0, f + modes_, 2 * modes_);
    }
    gemm('N', 'T', modes_, terms_, 2 * points, 1, moments, modes_, radial_.data(), terms_, 0, c, modes_);
    std::ranges::fill(potential, 0.);
    for (const auto& entry : couplings_)
        potential[entry.pair] += entry.gaunt * c[entry.coefficient];
    return sum;
}
} // namespace ATV::cpu::gpw::internal
