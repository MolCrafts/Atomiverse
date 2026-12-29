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
                                  const ExactJK* cache, double budget_mb, bool unrestricted, bool frozen)
{
    // Both the packed HF cache and one expanded n² row per unordered
    // bra pair remain live throughout self-consistent propagation.
    const double bytes =
        eri_bytes + (cache ? cache->cache_bytes() + (frozen ? 0. : n * (n + 1) / 2 * n * n * sizeof(double)) : 0.) +
        n * n * sizeof(const double*) + static_cast<double>(snapshots.count()) * sizeof(ATV::scf::RTSample) +
        (snapshots.size() + (unrestricted ? 48. : 24.)) * n * n * sizeof(std::complex<double>);
    if (!(bytes <= budget_mb * 1e6))
        throw std::length_error("RTTDHF workspace and snapshots exceed reference max_memory_mb");
}

RTOrbitals::RTOrbitals(const RealMatrix& c, int occupied, double weight)
    : weight_(weight), q(xt::zeros<Complex>({c.shape()[1], static_cast<std::size_t>(occupied)})),
      p({c.shape()[0], c.shape()[0]}), h({c.shape()[1], c.shape()[1]}),
      position{RTMatrix(h.shape()), RTMatrix(h.shape()), RTMatrix(h.shape())}, c_(c),
      ao_({c.shape()[0], static_cast<std::size_t>(occupied)}), f_(p.shape()), work_(c.shape()), half_(q.shape()),
      term_(q.shape()), next_(q.shape()), d_(h.shape()), square_(h.shape())
{
    for (int i = 0; i < occupied; ++i)
        q(i, i) = 1;
    density(q);
}

RTPropagator::RTPropagator(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core,
                           const xt::xtensor<double, 4>& eri, const ExactJK* cache)
    : core_(core), rows_(core.size())
{
    using Spin = SlaterDeterminant::Spin;
    channels.reserve(det.restricted() ? 1 : 2);
    channels.emplace_back(det.coefficients(Spin::alpha), det.n_electrons(Spin::alpha), det.restricted() ? 2. : 1.);
    if (!det.restricted())
        channels.emplace_back(det.coefficients(Spin::beta), det.n_electrons(Spin::beta), 1.);
    const auto n = core.shape()[0];
    if (cache)
    {
        // Expand each symmetric bra once. Null rows denote exact zeros in
        // the HF cache, including pairs removed by its Schwarz screen.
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
}

void RTOrbitals::density(const RTMatrix& state)
{
    if (!state.size())
    {
        p.fill(0.);
        return;
    }
    product(ao_, c_, state);
    product(p, ao_, ao_, 'N', 'C', weight_);
}

void RTPropagator::fock()
{
    const int n = static_cast<int>(core_.shape()[0]);
    // For (ij|kl) accumulate J_ji from the total real density and K_ki
    // from P_lj of each spin. Real ERIs cancel only the imaginary Coulomb
    // term. One worker owns column i of both Focks throughout.
    auto contract = [&]<std::size_t Spins>() {
#pragma omp parallel for if (n >= 24)
        for (int i = 0; i < n; ++i)
        {
            for (std::size_t a = 0; a < Spins; ++a)
                for (int j = 0; j < n; ++j)
                    channels[a].f_(j, i) = core_(j, i);
            for (int j = 0; j < n; ++j)
            {
                const auto* row = rows_[i * n + j];
                if (!row)
                    continue;
                double coulomb = 0;
                for (int k = 0; k < n; ++k)
                {
                    const auto* g = row + static_cast<std::ptrdiff_t>(k) * n;
                    // Contiguous ERIs and density columns. Reduction order may vary
                    // within the 1e-10 RHF and 1e-6 UHF dipole tolerances (e Bohr).
                    using V = xsimd::batch<double>;
                    using C = xsimd::batch<Complex>;
                    V direct(0.);
                    std::array<V, Spins> real, imag;
                    real.fill(V(0.));
                    imag.fill(V(0.));
                    int l = 0;
                    constexpr int width = V::size;
                    for (; l <= n - width; l += width)
                    {
                        const auto integrals = V::load_unaligned(g + l);
                        V total(0.);
                        for (std::size_t a = 0; a < Spins; ++a)
                        {
                            const auto& p = channels[a].p;
                            total += C::load_unaligned(&p(l, k)).real();
                            const auto exchange = C::load_unaligned(&p(l, j));
                            real[a] = xsimd::fma(integrals, exchange.real(), real[a]);
                            imag[a] = xsimd::fma(integrals, exchange.imag(), imag[a]);
                        }
                        direct = xsimd::fma(integrals, total, direct);
                    }
                    coulomb += xsimd::reduce_add(direct);
                    for (std::size_t a = 0; a < Spins; ++a)
                    {
                        auto& spin = channels[a];
                        Complex exchange(xsimd::reduce_add(real[a]), xsimd::reduce_add(imag[a]));
                        for (int tail = l; tail < n; ++tail)
                        {
                            coulomb += g[tail] * spin.p(tail, k).real();
                            exchange += g[tail] * spin.p(tail, j);
                        }
                        spin.f_(k, i) -= (Spins == 1 ? .5 : 1.) * exchange;
                    }
                }
                for (std::size_t a = 0; a < Spins; ++a)
                    channels[a].f_(j, i) += coulomb;
            }
        }
    };
    if (channels.size() == 1)
        contract.operator()<1>();
    else
        contract.operator()<2>();
    for (auto& spin : channels)
    {
        product(spin.work_, spin.f_, spin.c_);
        product(spin.h, spin.c_, spin.work_, 'C');
    }
}

void RTOrbitals::action(const RTMatrix& generator, double time, RTMatrix& state)
{
    if (!state.size())
        return;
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
    for (auto& spin : channels)
    {
        std::copy_n(spin.q.data(), spin.q.size(), spin.half_.data());
        spin.action(spin.h, dt / 2, spin.half_);
        spin.density(spin.half_);
    }
    // Both predictors must be ready before rebuilding the shared Coulomb
    // potential. The full step still starts from the original columns.
    fock();
    for (auto& spin : channels)
    {
        spin.action(spin.h, dt, spin.q);
        spin.density(spin.q);
    }
}

void RTPropagator::sample(ATV::scf::RTSample& out, const xt::xtensor<double, 2>& overlap,
                          const std::array<double, 3>& nuclear)
{
    out.dipole = nuclear;
    if (channels.size() == 2)
        out.spin_electrons.emplace();
    for (std::size_t a = 0; a < channels.size(); ++a)
    {
        auto& spin = channels[a];
        if (!spin.q.size())
            continue;
        product(spin.d_, spin.q, spin.q, 'N', 'C', spin.weight_);
        product(spin.square_, spin.d_, spin.d_);
        for (std::size_t i = 0; i < spin.d_.size(); ++i)
        {
            const Complex value = spin.d_.data()[i];
            out.idempotency = std::max(out.idempotency, std::abs(spin.square_.data()[i] - spin.weight_ * value));
            for (int axis = 0; axis < 3; ++axis)
                out.dipole[axis] -= value.real() * spin.position[axis].data()[i].real();
        }
        const auto& p = spin.p;
        double count = 0;
        for (std::size_t i = 0; i < p.shape()[0]; ++i)
        {
            for (std::size_t j = 0; j < p.shape()[1]; ++j)
            {
                count += p(i, j).real() * overlap(j, i);
                out.hermiticity = std::max(out.hermiticity, std::abs(p(i, j) - std::conj(p(j, i))));
            }
        }
        out.electrons += count;
        if (out.spin_electrons)
            (*out.spin_electrons)[a] = count;
        for (std::size_t i = 0; i < out.density.size(); ++i)
            out.density[i] += p.data()[i];
    }
    if (!std::isfinite(out.electrons) || !std::isfinite(out.dipole[0] + out.dipole[1] + out.dipole[2]))
        throw std::runtime_error("RTTDHF: nonfinite trajectory");
}
} // namespace ATV::cpu::scf::internal
