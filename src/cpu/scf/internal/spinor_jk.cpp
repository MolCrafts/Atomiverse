#include "atomiverse/cpu/scf/internal/spinor_jk.h"

#include <cmath>
#include <complex>
#include <stdexcept>

#include "atomiverse/cpu/scf/internal/integral_view.h"

namespace ATV::cpu::scf::internal
{
SpinorJK::SpinorJK(const IntegralView& ints)
{
    if (ints.shells.empty() || ints.ERI.size() || ints.n_basis <= 0)
        throw std::invalid_argument("SpinorJK requires AO shells without stored ERIs");
    engine_.prepare(ints, 0., false, 0., 1e-13);
    const auto n = static_cast<std::size_t>(ints.n_basis);
    for (auto& p : densities_)
        p.resize({n, n});
    j_ = zeros(2 * ints.n_basis, 2 * ints.n_basis);
    k_.resize(j_.shape());
    engine_.prepare_step(requests());
}

std::array<JKRequest, 4> SpinorJK::requests()
{
    std::array<JKRequest, 4> batch;
    for (std::size_t t = 0; t < batch.size(); ++t)
        batch[t] = {&densities_[t], t == 0 ? &coulomb_ : nullptr, &exchange_[t], 1., static_cast<int>(t)};
    return batch;
}

void SpinorJK::step(const ComplexMatrix& density)
{
    if (density.shape() != j_.shape())
        throw std::invalid_argument("SpinorJK requires a square density of twice the AO dimension");
    const auto n = density.shape(0) / 2;
    for (std::size_t i = 0; i < 2 * n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const auto z = density(i, j);
            if (!std::isfinite(z.real()) || !std::isfinite(z.imag()) || z != std::conj(density(j, i)))
                throw std::invalid_argument("SpinorJK requires a finite Hermitian density");
        }
    }

    // Pair interchange gives K[X^T] = K[X]^T. Pack symmetric Re and skew Im
    // into one real density per Hermitian block. J annihilates the skew part.
    // The unrestricted alpha-beta block needs two independent orientations.
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const auto a = density(i, j);
            const auto d = density(i + n, j + n);
            const auto b = density(i, j + n);
            const double aa = a.real() + a.imag();
            const double bb = d.real() + d.imag();
            densities_[0](i, j) = aa + bb;
            densities_[1](i, j) = aa - bb;
            densities_[2](i, j) = b.real();
            densities_[3](i, j) = b.imag();
        }
    }
    engine_.step(requests());
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const auto decode = [&](const RealMatrix& y) {
                return std::complex<double>{0.5 * (y(i, j) + y(j, i)), 0.5 * (y(i, j) - y(j, i))};
            };
            const auto sum = decode(exchange_[0]);
            const auto difference = decode(exchange_[1]);
            j_(i, j) = j_(i + n, j + n) = coulomb_(i, j);
            k_(i, j) = 0.5 * (sum + difference);
            k_(i + n, j + n) = 0.5 * (sum - difference);
            k_(i, j + n) = {exchange_[2](i, j), exchange_[3](i, j)};
            k_(j + n, i) = std::conj(k_(i, j + n));
        }
    }
}
} // namespace ATV::cpu::scf::internal
