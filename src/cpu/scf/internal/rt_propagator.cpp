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
        n * n * (sizeof(const double*) + (unrestricted ? sizeof(double) : 0)) +
        static_cast<double>(snapshots.count()) * sizeof(ATV::scf::RTSample) +
        (snapshots.size() + (unrestricted ? 48. : 24.)) * n * n * sizeof(std::complex<double>);
    if (!(bytes <= budget_mb * 1e6))
        throw std::length_error("RTTDHF workspace and snapshots exceed reference max_memory_mb");
}

RTOrbitals::RTOrbitals(const RealMatrix& c, int occupied, double weight)
    : weight_(weight), q_(xt::zeros<Complex>({c.shape()[1], static_cast<std::size_t>(occupied)})),
      h_({c.shape()[1], c.shape()[1]}), c_(c), ao_({c.shape()[0], static_cast<std::size_t>(occupied)}),
      f_({c.shape()[0], c.shape()[0]}), work_(c.shape()), half_(q_.shape()), term_(q_.shape()), next_(q_.shape()),
      d_(h_.shape()), square_(h_.shape())
{
    for (int i = 0; i < occupied; ++i)
        q_(i, i) = 1;
}

RTPropagator::RTPropagator(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core,
                           const xt::xtensor<double, 4>& eri, const ExactJK* cache)
    : det_(det), core_(core), rows_(core.size())
{
    using Spin = SlaterDeterminant::Spin;
    channels_.reserve(det.restricted() ? 1 : 2);
    channels_.emplace_back(det.coefficients(Spin::alpha), det.n_electrons(Spin::alpha), det.restricted() ? 2. : 1.);
    if (!det.restricted())
    {
        channels_.emplace_back(det.coefficients(Spin::beta), det.n_electrons(Spin::beta), 1.);
        coulomb_density_.resize(core.shape());
    }
    for (auto& spin : channels_)
    {
        auto& p = densities_.emplace_back(core.shape());
        spin.density(spin.q_, p);
    }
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

void RTOrbitals::transform(const RTMatrix& ao)
{
    product(work_, ao, c_);
    product(h_, c_, work_, 'C');
}

void RTOrbitals::density(const RTMatrix& state, RTMatrix& out)
{
    if (!state.size())
    {
        out.fill(0.);
        return;
    }
    product(ao_, c_, state);
    product(out, ao_, ao_, 'N', 'C', weight_);
}

template <std::size_t Spins>
void RTPropagator::contract_(std::span<const RTMatrix> densities)
{
    const int n = static_cast<int>(core_.shape()[0]);
    if constexpr (Spins == 2)
    {
        // The real spin sum depends only on the ket pair, even at half time.
        for (std::size_t i = 0; i < core_.size(); ++i)
            coulomb_density_.data()[i] = densities[0].data()[i].real() + densities[1].data()[i].real();
    }
    // For (ij|kl) accumulate J_ji from the total real density and K_ki
    // from P_lj of each spin. Real ERIs cancel only the imaginary Coulomb
    // term. One worker owns column i of both Focks throughout.
#pragma omp parallel for if (n >= 24)
    for (int i = 0; i < n; ++i)
    {
        for (std::size_t a = 0; a < Spins; ++a)
        {
            for (int j = 0; j < n; ++j)
                channels_[a].f_(j, i) = core_(j, i);
        }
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
                std::array<V, Spins> real;
                std::array<V, Spins> imag;
                real.fill(V(0.));
                imag.fill(V(0.));
                int l = 0;
                constexpr int width = V::size;
                for (; l <= n - width; l += width)
                {
                    const auto integrals = V::load_unaligned(g + l);
                    V total;
                    if constexpr (Spins == 2)
                        total = V::load_unaligned(&coulomb_density_(l, k));
                    else
                        total = C::load_unaligned(&densities[0](l, k)).real();
                    direct = xsimd::fma(integrals, total, direct);
                    for (std::size_t a = 0; a < Spins; ++a)
                    {
                        const auto exchange = C::load_unaligned(&densities[a](l, j));
                        real[a] = xsimd::fma(integrals, exchange.real(), real[a]);
                        imag[a] = xsimd::fma(integrals, exchange.imag(), imag[a]);
                    }
                }
                coulomb += xsimd::reduce_add(direct);
                for (int tail = l; tail < n; ++tail)
                {
                    if constexpr (Spins == 2)
                        coulomb += g[tail] * coulomb_density_(tail, k);
                    else
                        coulomb += g[tail] * densities[0](tail, k).real();
                }
                for (std::size_t a = 0; a < Spins; ++a)
                {
                    auto& spin = channels_[a];
                    Complex exchange(xsimd::reduce_add(real[a]), xsimd::reduce_add(imag[a]));
                    for (int tail = l; tail < n; ++tail)
                        exchange += g[tail] * densities[a](tail, j);
                    spin.f_(k, i) -= (Spins == 1 ? .5 : 1.) * exchange;
                }
            }
            for (std::size_t a = 0; a < Spins; ++a)
                channels_[a].f_(j, i) += coulomb;
        }
    }
}

void RTPropagator::fock(std::span<const RTMatrix> densities)
{
    if (densities.size() != channels_.size() ||
        std::ranges::any_of(densities, [&](const auto& p) { return p.shape() != core_.shape(); }))
        throw std::invalid_argument("RTTDHF requires one AO density per spin channel");
    if (channels_.size() == 1)
    {
        contract_<1>(densities);
    }
    else
    {
        contract_<2>(densities);
    }
    for (auto& spin : channels_)
        spin.transform(spin.f_);
}

void RTOrbitals::action(const RTMatrix& generator, double time, RTMatrix& state)
{
    if (generator.shape() != h_.shape() || state.shape() != q_.shape())
        throw std::invalid_argument("RTTDHF exponential requires matching orbital dimensions");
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

void RTPropagator::impulse(const RTPosition& position, const ATV::scf::internal::RTImpulse& field)
{
    using Spin = SlaterDeterminant::Spin;
    // Transform the common AO impulse only once per spin.
    const RTMatrix kick = field.kick[0] * position[0] + field.kick[1] * position[1] + field.kick[2] * position[2];
    for (std::size_t a = 0; a < channels_.size(); ++a)
    {
        auto& spin = channels_[a];
        spin.transform(kick);
        spin.action(spin.h_, 1., spin.q_);
        spin.density(spin.q_, densities_[a]);
        if (field.frozen)
        {
            spin.h_.fill(0.);
            const auto& eps = det_.orbital_energies(a == 0 ? Spin::alpha : Spin::beta);
            for (std::size_t i = 0; i < eps.size(); ++i)
                spin.h_(i, i) = std::polar(1., -eps(i) * field.dt);
        }
    }
}

void RTPropagator::advance_frozen()
{
    for (std::size_t a = 0; a < channels_.size(); ++a)
    {
        auto& spin = channels_[a];
        for (std::size_t j = 0; j < spin.q_.shape()[1]; ++j)
        {
            for (std::size_t i = 0; i < spin.q_.shape()[0]; ++i)
                spin.q_(i, j) *= spin.h_(i, i);
        }
        spin.density(spin.q_, densities_[a]);
    }
}

void RTPropagator::midpoint(double dt)
{
    fock(densities_);
    for (std::size_t a = 0; a < channels_.size(); ++a)
    {
        auto& spin = channels_[a];
        std::copy_n(spin.q_.data(), spin.q_.size(), spin.half_.data());
        spin.action(spin.h_, dt / 2, spin.half_);
        spin.density(spin.half_, densities_[a]);
    }
    // Both predictors must be ready before rebuilding the shared Coulomb
    // potential. The full step still starts from the original columns.
    fock(densities_);
    for (std::size_t a = 0; a < channels_.size(); ++a)
    {
        auto& spin = channels_[a];
        spin.action(spin.h_, dt, spin.q_);
        spin.density(spin.q_, densities_[a]);
    }
}

void RTPropagator::sample(ATV::scf::RTSample& out, const xt::xtensor<double, 2>& overlap, const RTPosition& position,
                          const std::array<double, 3>& nuclear)
{
    out.dipole = nuclear;
    if (channels_.size() == 2)
        out.spin_electrons.emplace();
    for (std::size_t a = 0; a < channels_.size(); ++a)
    {
        auto& spin = channels_[a];
        if (!spin.q_.size())
            continue;
        product(spin.d_, spin.q_, spin.q_, 'N', 'C', spin.weight_);
        product(spin.square_, spin.d_, spin.d_);
        for (std::size_t i = 0; i < spin.d_.size(); ++i)
        {
            const Complex value = spin.d_.data()[i];
            out.idempotency = std::max(out.idempotency, std::abs(spin.square_.data()[i] - spin.weight_ * value));
        }
        const auto& p = densities_[a];
        double count = 0;
        for (std::size_t i = 0; i < p.shape()[0]; ++i)
        {
            for (std::size_t j = 0; j < p.shape()[1]; ++j)
            {
                count += p(i, j).real() * overlap(j, i);
                for (int axis = 0; axis < 3; ++axis)
                    out.dipole[axis] -= p(i, j).real() * position[axis](j, i);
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
