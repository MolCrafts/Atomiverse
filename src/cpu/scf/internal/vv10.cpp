/// @file cpu/scf/internal/vv10.cpp
/// @brief Pair sums of the VV10 nonlocal correlation and their contraction to a potential.
///
/// With q = w·n, ω = √(C|∇n|⁴/n⁴ + 4πn/3), κ = (3πb/2)(n/9π)^(1/6),
/// β = (3/b²)^(3/4)/32 and, for a pair of points at the distance d,
/// g = κᵢ + ωᵢd², h = κⱼ + ωⱼd², the kernel is Φ = −3/(2gh(g+h)). The sums
///     F = −3/2 Σⱼ qⱼ r,   U = Σⱼ qⱼ (2g+h) h r²,   W = Σⱼ d² qⱼ (2g+h) h r²,
/// with r = 1/(gh(g+h)) give E = Σᵢ qᵢ(β + F/2). E is symmetric in the pair, so that
///     ∂E/∂n = β + F + 3/2 [Uκ/6 + W(2πn/3 − 2C|∇n|⁴/n⁴)/ω],
///     ∂E/∂|∇n|² = 3/2 W C|∇n|²/(n³ω).

#include "atomiverse/cpu/scf/internal/vv10.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <omp.h>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/xc_density.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using Batch = xsimd::batch<double>;
constexpr double pi = std::numbers::pi;
constexpr double b_parameter = 6.;
constexpr double c_parameter = .01;
/// Points with a smaller density [1/Bohr³] carry no nonlocal correlation.
constexpr double density_cutoff = 1e-8;
constexpr std::size_t tile = 128;
static_assert(tile % Batch::size == 0);
} // namespace

void VV10::prepare(std::size_t points, int nao)
{
    for (auto* a : {&x_, &y_, &z_, &q_, &omega_, &kappa_, &n_, &s_, &density_, &vn_, &vs_})
        a->resize(points + Batch::size);
    grad_.resize(3 * points);
    index_.resize(points);
    scratch_.resize(omp_get_max_threads());
    const auto n = static_cast<std::size_t>(nao);
    for (auto& work : scratch_)
    {
        for (auto* a : {&work.f, &work.u, &work.w})
            a->resize(points + Batch::size);
        for (auto* a : {&work.p, &work.block, &work.local})
            a->resize(n * n);
        work.t.resize(n * XCGridBasis::kBlockSize);
    }
}

double VV10::add(const XCGridBasis& basis, const MolecularGrid& grid, const RealMatrix& alpha, const RealMatrix& beta,
                 RealMatrix& potential)
{
    total_density_(basis, alpha, beta);
    gather_points_(basis, grid);
    sum_pairs_();
    const double energy = derivatives_();
    add_potential_(basis, grid, potential);
    return energy;
}

void VV10::total_density_(const XCGridBasis& basis, const RealMatrix& alpha, const RealMatrix& beta)
{
    std::ranges::fill(density_, 0.);
#pragma omp parallel for num_threads(scratch_.size())
    for (const auto& b : basis.blocks)
    {
        const std::size_t m = b.ao.size();
        if (!m)
            continue;
        auto& work = scratch_[omp_get_thread_num()];
        for (std::size_t j = 0; j < m; ++j)
        {
            for (std::size_t i = 0; i < m; ++i)
                work.p[j * m + i] = alpha(b.ao[i], b.ao[j]) + beta(b.ao[i], b.ao[j]);
        }
        const double* d[] = {b.dx.data(), b.dy.data(), b.dz.data()};
        contract_xc_density(b.ng, static_cast<int>(m), b.phi.data(), d, work.p.data(), work.t.data(),
                            density_.data() + b.g0, grad_.data() + 3 * static_cast<std::ptrdiff_t>(b.g0), nullptr);
    }
}

void VV10::gather_points_(const XCGridBasis& basis, const MolecularGrid& grid)
{
    const double kappa_scale = 1.5 * pi * b_parameter * std::pow(9 * pi, -1. / 6);
    count_ = 0;
    for (const auto& b : basis.blocks)
    {
        const double* grad = grad_.data() + 3 * static_cast<std::ptrdiff_t>(b.g0);
        for (int g = 0; g < b.ng; ++g)
        {
            const std::size_t k = b.g0 + g;
            if (density_[k] < density_cutoff)
                continue;
            const auto& p = grid.points[k];
            const std::size_t i = count_++;
            index_[i] = k;
            x_[i] = p.x;
            y_[i] = p.y;
            z_[i] = p.z;
            n_[i] = density_[k];
            q_[i] = n_[i] * p.weight;
            s_[i] = 0;
            for (int a = 0; a < 3; ++a)
            {
                const double u = grad[a * b.ng + g];
                s_[i] += u * u;
            }
            const double t = s_[i] / (n_[i] * n_[i]);
            omega_[i] = std::sqrt(c_parameter * t * t + 4 * pi * n_[i] / 3);
            kappa_[i] = kappa_scale * std::pow(n_[i], 1. / 6);
        }
    }
    // Padding without weight keeps the last SIMD batch finite.
    for (std::size_t j = count_; j % Batch::size; ++j)
    {
        x_[j] = y_[j] = z_[j] = q_[j] = omega_[j] = 0;
        kappa_[j] = 1;
    }
}

void VV10::sum_pairs_()
{
    for (auto& work : scratch_)
    {
        for (auto* a : {&work.f, &work.u, &work.w})
            std::ranges::fill(*a, 0.);
    }
    // The denominator is symmetric. Visit a pair of different tiles once and
    // add to both; a diagonal tile holds every ordered pair and the self pairs.
#pragma omp parallel for num_threads(scratch_.size()) schedule(dynamic, 1)
    for (std::size_t ii = 0; ii < count_; ii += tile)
    {
        auto& work = scratch_[omp_get_thread_num()];
        const auto accumulate = [&]<bool reverse>(std::size_t jj) {
            for (std::size_t i = ii; i < std::min(ii + tile, count_); ++i)
            {
                Batch f(0.);
                Batch u(0.);
                Batch w(0.);
                for (std::size_t j = jj; j < std::min(jj + tile, count_); j += Batch::size)
                {
                    const auto load = [j](const Buffer& a) { return Batch::load_aligned(a.data() + j); };
                    const Batch dx = Batch(x_[i]) - load(x_);
                    const Batch dy = Batch(y_[i]) - load(y_);
                    const Batch dz = Batch(z_[i]) - load(z_);
                    const Batch d2 = dx * dx + dy * dy + dz * dz;
                    const Batch g = Batch(kappa_[i]) + Batch(omega_[i]) * d2;
                    const Batch h = load(kappa_) + load(omega_) * d2;
                    const Batch r = Batch(1.) / (g * h * (g + h));
                    const Batch t = load(q_) * r;
                    const Batch a = t * h * (g + g + h) * r;
                    f += t;
                    u += a;
                    w += d2 * a;
                    if constexpr (reverse)
                    {
                        const Batch v = Batch(q_[i]) * r;
                        const Batch b = v * g * (h + h + g) * r;
                        (load(work.f) + v).store_aligned(work.f.data() + j);
                        (load(work.u) + b).store_aligned(work.u.data() + j);
                        (load(work.w) + d2 * b).store_aligned(work.w.data() + j);
                    }
                }
                work.f[i] += xsimd::reduce_add(f);
                work.u[i] += xsimd::reduce_add(u);
                work.w[i] += xsimd::reduce_add(w);
            }
        };
        accumulate.operator()<false>(ii);
        for (std::size_t jj = ii + tile; jj < count_; jj += tile)
            accumulate.operator()<true>(jj);
    }
}

double VV10::derivatives_()
{
    const double beta = std::pow(3 / (b_parameter * b_parameter), .75) / 32;
    double energy = 0;
    std::ranges::fill(vn_, 0.);
    std::ranges::fill(vs_, 0.);
#pragma omp parallel for reduction(+ : energy)
    for (std::size_t i = 0; i < count_; ++i)
    {
        double f = 0.;
        double u = 0.;
        double w = 0.;
        for (const auto& work : scratch_)
        {
            f += work.f[i];
            u += work.u[i];
            w += work.w[i];
        }
        f *= -1.5;
        const double t = s_[i] / (n_[i] * n_[i]);
        energy += q_[i] * (beta + .5 * f);
        vn_[index_[i]] =
            beta + f + 1.5 * (u * kappa_[i] / 6 + w * (2 * pi * n_[i] / 3 - 2 * c_parameter * t * t) / omega_[i]);
        vs_[index_[i]] = 1.5 * w * c_parameter * t / (n_[i] * omega_[i]);
    }
    return energy;
}

void VV10::add_potential_(const XCGridBasis& basis, const MolecularGrid& grid, RealMatrix& potential)
{
    const std::size_t nao = potential.shape()[0];
    for (auto& work : scratch_)
        std::ranges::fill(work.local, 0.);
    // The integrand w[∂E/∂n φφ + 2 ∂E/∂|∇n|² ∇n·∇(φφ)] is half of itself plus its transpose.
#pragma omp parallel for num_threads(scratch_.size())
    for (const auto& b : basis.blocks)
    {
        const std::size_t m = b.ao.size();
        const std::size_t ng = b.ng;
        if (!m)
            continue;
        auto& work = scratch_[omp_get_thread_num()];
        const double* d[] = {b.dx.data(), b.dy.data(), b.dz.data()};
        const double* grad = grad_.data() + 3 * static_cast<std::ptrdiff_t>(b.g0);
        for (std::size_t j = 0; j < m; ++j)
        {
            for (std::size_t g = 0; g < ng; ++g)
            {
                const std::size_t k = b.g0 + g;
                const std::size_t l = j * ng + g;
                double dot = 0;
                for (int a = 0; a < 3; ++a)
                    dot += grad[a * ng + g] * d[a][l];
                work.t[l] = grid.points[k].weight * (.5 * vn_[k] * b.phi.data()[l] + 2 * vs_[k] * dot);
            }
        }
        const int order = static_cast<int>(m);
        linalg::internal::gemm('T', 'N', order, order, b.ng, 1., b.phi.data(), b.ng, work.t.data(), b.ng, 0.,
                               work.block.data(), order);
        for (std::size_t j = 0; j < m; ++j)
        {
            for (std::size_t i = 0; i < m; ++i)
                work.local[b.ao[j] * nao + b.ao[i]] += work.block[j * m + i] + work.block[i * m + j];
        }
    }
    for (const auto& work : scratch_)
    {
        for (std::size_t j = 0; j < nao; ++j)
        {
            for (std::size_t i = 0; i < nao; ++i)
                potential(i, j) += work.local[j * nao + i];
        }
    }
}

} // namespace ATV::cpu::scf::internal
