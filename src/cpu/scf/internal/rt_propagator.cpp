#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "exact_jk_contraction.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
using Complex = std::complex<double>;

// Products always overwrite an existing matrix, including rectangular
// occupied blocks. c_mul returns a newly allocated row-major matrix.
void product(RTMatrix& out, const RTMatrix& a, const RTMatrix& b, char left = 'N', char right = 'N',
             Complex scale = 1.0)
{
    const int m = static_cast<int>(out.shape()[0]);
    const int n = static_cast<int>(out.shape()[1]);
    const int k = static_cast<int>(a.shape()[left == 'N' ? 1 : 0]);
    const int lda = static_cast<int>(a.shape()[0]);
    const int ldb = static_cast<int>(b.shape()[0]);
    constexpr double zero[2] = {};
    zgemm_(&left, &right, &m, &n, &k, reinterpret_cast<const double*>(&scale),
           reinterpret_cast<const double*>(a.data()), &lda, reinterpret_cast<const double*>(b.data()), &ldb, zero,
           reinterpret_cast<double*>(out.data()), &m);
}
} // namespace

void RTPropagator::require_memory(double n, const ATV::scf::internal::RTSnapshots& snapshots, double eri_bytes,
                                  const ExactJK* cache, double budget_mb)
{
    // Both the packed RHF cache and one expanded n² row per unordered
    // bra pair remain live throughout self-consistent propagation.
    const double bytes = eri_bytes + (cache ? cache->cache_bytes() + n * (n + 1) / 2 * n * n * sizeof(double) : 0.) +
                         n * n * sizeof(const double*) +
                         static_cast<double>(snapshots.count()) * sizeof(ATV::scf::RTSample) +
                         (snapshots.size() + 24.) * n * n * sizeof(std::complex<double>);
    if (!(bytes <= budget_mb * 1e6))
        throw std::length_error("RTTDHF workspace and snapshots exceed RHF max_memory_mb");
}

RTPropagator::RTPropagator(const RealMatrix& c, int occupied, const xt::xtensor<double, 2>& core,
                           const xt::xtensor<double, 4>& eri, const ExactJK* cache)
    : q(xt::zeros<Complex>({c.shape()[1], static_cast<std::size_t>(occupied)})), p(core.shape()),
      h({c.shape()[1], c.shape()[1]}), position{RTMatrix(h.shape()), RTMatrix(h.shape()), RTMatrix(h.shape())},
      core_(core), rows_(core.size()), c_(c), ao_({c.shape()[0], static_cast<std::size_t>(occupied)}), f_(core.shape()),
      work_(c.shape()), half_(q.shape()), term_(q.shape()), next_(q.shape()), d_(h.shape()), square_(h.shape())
{
    const auto n = core.shape()[0];
    if (cache)
    {
        // Expand each symmetric bra once. Null rows denote exact zeros in
        // the RHF cache, including pairs removed by its Schwarz screen.
        const auto pairs = n * (n + 1) / 2;
        pair_rows_.resize({pairs, n, n});
#pragma omp parallel for schedule(dynamic) if (n >= 24)
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                const auto ij = exact_jk_detail::pair_index(i, j);
                auto* row = &pair_rows_(ij, 0, 0);
                cache->unpack_coulomb_cache_row(ij, row);
                if (std::any_of(row, row + n * n, [](double v) { return v != 0.; }))
                    rows_[i * n + j] = rows_[j * n + i] = row;
            }
        }
    }
    else if (eri.size())
    {
        for (std::size_t i = 0; i < n * n; ++i)
            rows_[i] = eri.data() + i * n * n;
    }
    for (int i = 0; i < occupied; ++i)
        q(i, i) = 1;
    density(q);
}

void RTPropagator::density(const RTMatrix& state)
{
    product(ao_, c_, state);
    product(p, ao_, ao_, 'N', 'C', 2.);
}

void RTPropagator::fock()
{
    const int n = static_cast<int>(p.shape()[0]);
    // Each worker owns column i. For (ij|kl), add J_ji and K_ki.
    // Real ERIs cancel the imaginary Coulomb term by k,l symmetry.
#pragma omp parallel for if (n >= 24)
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            f_(j, i) = core_(j, i);
        for (int j = 0; j < n; ++j)
        {
            const auto* row = rows_[i * n + j];
            if (!row)
                continue;
            double coulomb = 0;
            for (int k = 0; k < n; ++k)
            {
                const auto* g = row + static_cast<std::ptrdiff_t>(k) * n;
                // Column-major P and the last ERI index are contiguous.
                // Reduction order may vary within the 1e-10 trajectory floor.
                using V = xsimd::batch<double>;
                using C = xsimd::batch<Complex>;
                V direct(0.);
                V real(0.);
                V imag(0.);
                int l = 0;
                constexpr int width = V::size;
                for (; l <= n - width; l += width)
                {
                    const auto integrals = V::load_unaligned(g + l);
                    const auto exchange = C::load_unaligned(&p(l, j));
                    direct = xsimd::fma(integrals, C::load_unaligned(&p(l, k)).real(), direct);
                    real = xsimd::fma(integrals, exchange.real(), real);
                    imag = xsimd::fma(integrals, exchange.imag(), imag);
                }
                coulomb += xsimd::reduce_add(direct);
                double re = xsimd::reduce_add(real);
                double im = xsimd::reduce_add(imag);
                for (; l < n; ++l)
                {
                    coulomb += g[l] * p(l, k).real();
                    re += g[l] * p(l, j).real();
                    im += g[l] * p(l, j).imag();
                }
                f_(k, i) -= 0.5 * Complex(re, im);
            }
            f_(j, i) += coulomb;
        }
    }
    product(work_, f_, c_);
    product(h, c_, work_, 'C');
}

void RTPropagator::action(const RTMatrix& generator, double time, RTMatrix& state)
{
    // Infinity norm upper bounds the spectral radius. At x <= 1/2 the
    // degree-16 Taylor remainder exp(x)x^17/17! is below 3.6e-20.
    double norm = 0;
    for (std::size_t i = 0; i < generator.shape()[0]; ++i)
    {
        double row = 0;
        for (std::size_t j = 0; j < generator.shape()[1]; ++j)
            row += std::abs(generator(i, j));
        if (!std::isfinite(row))
            throw std::runtime_error("RTTDHF: nonfinite Hamiltonian");
        norm = std::max(row, norm);
    }
    const double scale = std::ceil(2 * std::abs(time) * norm);
    if (!(scale <= std::numeric_limits<int>::max()))
        throw std::overflow_error("RTTDHF: exponential scaling overflow");
    const int parts = static_cast<int>(scale);
    for (int part = 0; part < parts; ++part)
    {
        std::copy_n(state.data(), state.size(), term_.data());
        for (int j = 1; j <= 16; ++j)
        {
            product(next_, generator, term_, 'N', 'N', Complex(0, -time / parts / j));
            for (std::size_t i = 0; i < state.size(); ++i)
                state.data()[i] += next_.data()[i];
            std::swap(term_, next_);
        }
    }
}

void RTPropagator::midpoint(double dt)
{
    fock();
    std::copy_n(q.data(), q.size(), half_.data());
    action(h, dt / 2, half_);
    density(half_);
    fock();
    action(h, dt, q);
    density(q);
}

void RTPropagator::sample(ATV::scf::RTSample& out, const xt::xtensor<double, 2>& overlap,
                          const std::array<double, 3>& nuclear)
{
    product(d_, q, q, 'N', 'C', 2.);
    product(square_, d_, d_);
    out.dipole = nuclear;
    for (std::size_t i = 0; i < d_.size(); ++i)
    {
        const Complex value = d_.data()[i];
        out.idempotency = std::max(out.idempotency, std::abs(square_.data()[i] - 2. * value));
        for (int a = 0; a < 3; ++a)
            out.dipole[a] -= value.real() * position[a].data()[i].real();
    }
    for (std::size_t i = 0; i < p.shape()[0]; ++i)
    {
        for (std::size_t j = 0; j < p.shape()[1]; ++j)
        {
            out.electrons += p(i, j).real() * overlap(j, i);
            out.hermiticity = std::max(out.hermiticity, std::abs(p(i, j) - std::conj(p(j, i))));
        }
    }
    if (!std::isfinite(out.electrons) || !std::isfinite(out.dipole[0] + out.dipole[1] + out.dipole[2]))
        throw std::runtime_error("RTTDHF: nonfinite trajectory");
    if (!out.density.empty())
        std::copy_n(p.data(), p.size(), out.density.data());
}
} // namespace ATV::cpu::scf::internal
