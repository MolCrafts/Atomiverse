#include "atomiverse/cpu/planewave/internal/paw_one_center.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
namespace ATV::cpu::pw::internal
{
namespace
{
using linalg::internal::gemm;
using std::numbers::pi;
// Exact Gaunt integral for the Cartesian polynomial representation.
double gaunt(const RealHarmonic& left, const RealHarmonic& right, const RealHarmonic& angular)
{
    double g = 0;
    for (const auto& x : left)
    {
        for (const auto& y : right)
        {
            for (const auto& z : angular)
            {
                g += x.coeff * y.coeff * z.coeff *
                     sphere_monomial_integral(x.lx + y.lx + z.lx, x.ly + y.ly + z.ly, x.lz + y.lz + z.lz);
            }
        }
    }

    return g;
}
double simpson(int i, int n) { return (i == 0 || i == n - 1 ? 1 : (i % 2 ? 4 : 2)) / 3.; }
double derivative(const double* v, const std::vector<double>& r, int i)
{
    if (i == 0)
    {
        return (v[1] - v[0]) / (r[1] - r[0]);
    }
    if (i + 1 == static_cast<int>(r.size()))
    {
        return (v[i] - v[i - 1]) / (r[i] - r[i - 1]);
    }
    const double a = r[i] - r[i - 1];
    const double b = r[i + 1] - r[i];
    return (b * (v[i] - v[i - 1]) / a + a * (v[i + 1] - v[i]) / b) / (a + b);
}
} // namespace

double PawHarmonics::operator()(int lm, double x, double y, double z) const
{
    double value = 0;
    for (const auto& t : polynomials_[lm])
    {
        value += t.coeff * std::pow(x, t.lx) * std::pow(y, t.ly) * std::pow(z, t.lz);
    }
    return value;
}

PawHarmonics::PawHarmonics(int limit)
{
    for (int l = 0; l <= limit; ++l)
    {
        auto shell = real_spherical_harmonics_normalized(l);
        for (int m = 0; m <= 2 * l; ++m)
        {
            if (((m + 1) / 2) % 2)
            {
                for (auto& term : shell[m])
                {
                    term.coeff *= -1;
                }
            }
            polynomials_.push_back(std::move(shell[m]));
        }
    }
}

PawOneCenter::PawOneCenter(const NcPotentialData& data)
    : data_(data), harmonics_(2 * data.l_max), nr_(static_cast<int>(data.r.size()))
{
    const int limit = 2 * data.l_max;
    nm_ = (limit + 1) * (limit + 1);
    std::vector<int> lm;
    for (int i = 0; i < data.n_proj(); ++i)
    {
        const int l = data.kb[i].l;
        for (int k = l * l; k < (l + 1) * (l + 1); ++k)
        {
            shells_.push_back(i);
            lm.push_back(k);
        }
    }
    for (const auto& [indices, q] : data.paw->augmentation)
    {
        auto [a, b, l] = indices;
        PawChannel ch{a, b, l, &q, {}};
        int pair = 0;
        for (int i = 0; i < size(); ++i)
        {
            for (int j = i; j < size(); ++j, ++pair)
            {
                if (shells_[i] != a || shells_[j] != b)
                {
                    continue;
                }
                for (int k = l * l; k < (l + 1) * (l + 1); ++k)
                {
                    const double g = gaunt(harmonics_[lm[i]], harmonics_[lm[j]], harmonics_[k]);
                    if (std::abs(g) > 1e-13)
                    {
                        ch.products.push_back({pair, k, g});
                    }
                }
            }
        }
        channels_.push_back(std::move(ch));
    }
    angular_grid(limit);
    for (auto* a : {&u_, &v_})
    {
        a->resize(static_cast<std::size_t>(nr_) * nm_);
    }
    source_.resize(nr_);
    radial_.resize(nr_);
    for (auto* a : {&rho_, &energy_, &potential_, gradient_.data(), &gradient_[1], &gradient_[2], flux_.data(),
                    &flux_[1], &flux_[2]})
    {
        a->resize(static_cast<std::size_t>(nr_) * na_);
    }
}

void PawOneCenter::angular_grid(int limit)
{
    // Tensor product exact through degree 3L+2. The scalar channel
    // has no angular dependence, so a single point integrates it exactly.
    const int degree = 3 * limit + 2;
    const int nt = limit ? (degree + 2) / 2 : 1;
    const int np = limit ? degree + 1 + degree % 2 : 1;
    na_ = nt * np;
    for (int t = 0; t < nt; ++t)
    {
        double z = std::cos(pi * (t + .75) / (nt + .5));
        double slope = 0;
        for (int it = 0; it < 20; ++it)
        {
            slope = nt * (std::legendre(nt - 1, z) - z * std::legendre(nt, z)) / (1 - z * z);
            const double dz = std::legendre(nt, z) / slope;
            z -= dz;
            if (std::abs(dz) < 1e-15)
            {
                break;
            }
        }
        const double sine = std::sqrt(1 - z * z);
        for (int p = 0; p < np; ++p)
        {
            const double c = std::cos(2 * pi * p / np);
            const double s = std::sin(2 * pi * p / np);
            const double x = sine * c;
            const double y = sine * s;
            weights_.push_back(4 * pi / (np * sine * sine * slope * slope));
            for (int k = 0; k < nm_; ++k)
            {
                y_.push_back(harmonics_(k, x, y, z));
                double gx = 0;
                double gy = 0;
                double gz = 0;
                for (auto term : harmonics_[k])
                {
                    if (term.lx)
                    {
                        gx += term.coeff * term.lx * std::pow(x, term.lx - 1) * std::pow(y, term.ly) *
                              std::pow(z, term.lz);
                    }
                    if (term.ly)
                    {
                        gy += term.coeff * term.ly * std::pow(x, term.lx) * std::pow(y, term.ly - 1) *
                              std::pow(z, term.lz);
                    }
                    if (term.lz)
                    {
                        gz += term.coeff * term.lz * std::pow(x, term.lx) * std::pow(y, term.ly) *
                              std::pow(z, term.lz - 1);
                    }
                }
                dt_.push_back(z * (gx * c + gy * s) - sine * gz);
                dp_.push_back(-gx * s + gy * c);
            }
        }
    }
}

// On x=log(r), y=sqrt(r) v satisfies (-d²/dx²+(l+1/2)²)y=4π sqrt(r) u.
// Invert the uniform Numerov stencil using its decaying Green function,
// exp(-lambda |i-j|)/(2 b sinh(lambda)). Two sweeps per multipole give
// the regular and exterior solutions in O(nr), without a dense inverse.
double PawOneCenter::hartree()
{
    const auto& r = data_.r;
    const double h = data_.rab[0] / r[0];
    double energy = 0;
    for (int k = 0; k < nm_; ++k)
    {
        const double a = std::floor(std::sqrt(k)) + .5;
        const double b = 1 - a * a * h * h / 12;
        const double lambda = std::acosh(1 + a * a * h * h / (2 * b));
        const double decay = std::exp(-lambda);
        const double scale = 4 * pi * h * h / (24 * b * std::sinh(lambda));
        auto* potential = v_.data() + static_cast<std::ptrdiff_t>(k) * nr_;
        const auto* u = u_.data() + static_cast<std::ptrdiff_t>(k) * nr_;
        for (int i = 0; i < nr_; ++i)
        {
            source_[i] = std::sqrt(r[i]) * u[i];
        }
        double prev = 0;
        for (int i = 0; i < nr_; ++i)
        {
            radial_[i] = scale * (10 * source_[i] + (i ? source_[i - 1] : 0) + (i + 1 < nr_ ? source_[i + 1] : 0));
            prev = potential[i] = radial_[i] + decay * prev;
        }
        prev = 0;
        for (int i = nr_ - 1; i >= 0; --i)
        {
            potential[i] = (potential[i] + decay * prev) / std::sqrt(r[i]);
            prev = radial_[i] + decay * prev;
            energy += .5 * simpson(i, nr_) * data_.rab[i] * u[i] * potential[i];
        }
    }
    return energy;
}

double PawOneCenter::xc(bool rounded, const std::vector<double>& core)
{
    const auto& r = data_.r;
    gemm('N', 'N', nr_, na_, nm_, 1, u_.data(), nr_, y_.data(), nm_, 0, rho_.data(), nr_);
    for (int d = 1; d < 3; ++d)
    {
        gemm('N', 'N', nr_, na_, nm_, 1, u_.data(), nr_, d == 1 ? dt_.data() : dp_.data(), nm_, 0, gradient_[d].data(),
             nr_);
    }
    for (int a = 0; a < na_; ++a)
    {
        auto* rho = rho_.data() + static_cast<std::ptrdiff_t>(a) * nr_;
        for (int i = 0; i < nr_; ++i)
        {
            rho[i] = rho[i] / (r[i] * r[i]) + (core.empty() ? 0 : core[i]);
            for (int d = 1; d < 3; ++d)
            {
                gradient_[d][a * nr_ + i] /= r[i] * r[i] * r[i];
            }
        }
        for (int i = 0; i < nr_; ++i)
        {
            gradient_[0][a * nr_ + i] = derivative(rho, r, i);
        }
    }
    const double* grad[] = {gradient_[0].data(), gradient_[1].data(), gradient_[2].data()};
    double* flux[] = {flux_[0].data(), flux_[1].data(), flux_[2].data()};
    const int n = nr_ * na_;
    const int done = xc::restricted_pbe_batches(n, rho_.data(), grad, energy_.data(), potential_.data(), flux, rounded);
    // A negative reconstruction has a signed local contribution but
    // its gradient correction is evaluated at the absolute density.
    for (int i = 0; i < n; ++i)
    {
        if (i < done && rho_[i] >= 0)
        {
            continue;
        }
        double sigma = 0;
        for (const auto& g : gradient_)
        {
            sigma += g[i] * g[i] / 4;
        }
        const double rho = std::abs(rho_[i]) / 2;
        const auto point = xc::evaluate_xc(xc::XCType::PBE, rho, rho, sigma, sigma, sigma, rounded);
        energy_[i] = point.energy_density;
        if (rho_[i] < 0)
        {
            energy_[i] -= 2 * xc::evaluate_xc(xc::XCType::PBE, rho, rho, 0, 0, 0, rounded).energy_density;
        }
        potential_[i] = point.vrho_alpha;
        for (int d = 0; d < 3; ++d)
        {
            flux[d][i] = (point.vsigma_aa + .5 * point.vsigma_ab) * grad[d][i];
        }
    }
    double energy = 0;
    // The angular divergence projected on Y_lm is -<grad_Ω Y_lm,F>.
    // This weak form avoids singular cot(theta) factors at the poles.
    for (int a = 0; a < na_; ++a)
    {
        auto* f = flux[0] + static_cast<std::ptrdiff_t>(a) * nr_;
        for (int i = 0; i < nr_; ++i)
        {
            f[i] *= r[i] * r[i];
        }
        for (int i = 0; i < nr_; ++i)
        {
            const int j = a * nr_ + i;
            energy += weights_[a] * simpson(i, nr_) * data_.rab[i] * r[i] * r[i] * energy_[j];
            potential_[j] = weights_[a] * (potential_[j] - derivative(f, r, i) / (r[i] * r[i]));
            for (int d = 1; d < 3; ++d)
            {
                flux[d][j] *= weights_[a] / r[i];
            }
        }
    }
    gemm('N', 'T', nr_, nm_, na_, 1, potential_.data(), nr_, y_.data(), nm_, 1, v_.data(), nr_);
    for (int d = 1; d < 3; ++d)
    {
        gemm('N', 'T', nr_, nm_, na_, 1, flux[d], nr_, d == 1 ? dt_.data() : dp_.data(), nm_, 1, v_.data(), nr_);
    }
    return energy;
}

// Blöchl, Phys. Rev. B 50, 17953 (1994). Reconstruct u=r² rho=T P,
// then contract T^T W v with exactly the same sparse pair map. Each
// off-diagonal factor of two resides solely in the packed density.
std::array<double, 4> PawOneCenter::evaluate(std::span<const double> packed, std::span<double> delta, bool rounded)
{
    if (packed.size() != static_cast<std::size_t>(size() * (size() + 1) / 2) || delta.size() != packed.size())
    {
        throw std::invalid_argument("PAW: packed matrix size mismatch");
    }
    std::array<double, 4> result{};
    std::ranges::fill(delta, 0);
    const auto& paw = *data_.paw;
    for (int ps = 0; ps < 2; ++ps)
    {
        const double sign = ps ? -1 : 1;
        std::ranges::fill(u_, 0);
        apply_pairs(packed, delta, ps, false);
        result[ps] = sign * hartree();
        result[ps + 2] = sign * xc(rounded, ps ? data_.rho_core : paw.core);
        apply_pairs(packed, delta, ps, true);
    }
    return result;
}
void PawOneCenter::apply_pairs(std::span<const double> packed, std::span<double> delta, int ps, bool transpose)
{
    const auto& paw = *data_.paw;
    const double sign = ps ? -1 : 1;
    const int support = static_cast<int>(data_.kb.front().radial_points);
    const auto& phi = ps ? paw.ps : paw.ae;

    for (const auto& channel : channels_)
    {
        for (int i = 0; i < support; ++i)
        {
            const auto pair = phi[channel.i][i] * phi[channel.j][i];
            radial_[i] = (i < paw.augmentation_points ? pair : 0) + (ps ? (*channel.charge)[i] : 0);
            if (transpose)
            {
                radial_[i] *= sign * data_.rab[i] * simpson(i, support);
            }
        }
        for (const auto& term : channel.products)
        {
            const int base = term.lm * nr_;
            if (transpose)
            {
                double dot = 0;
                for (int i = 0; i < support; ++i)
                {
                    dot += v_[base + i] * radial_[i];
                }
                delta[term.pair] += dot * term.gaunt;
            }
            else
            {
                const double scale = packed[term.pair] * term.gaunt;
                for (int i = 0; i < support; ++i)
                {
                    u_[base + i] += scale * radial_[i];
                }
            }
        }
    }
}
} // namespace ATV::cpu::pw::internal
