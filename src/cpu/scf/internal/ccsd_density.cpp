#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/ccsd_lambda.h"

#include <cmath>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
void hermitize(CCSDDensityResult& result)
{
    // Hermitian observables reverse both pairs together. Interchanging
    // p and q alone would discard the exchange part of the two-body state.
    const auto n = result.rdm1.shape(0);
    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q <= p; ++q)
        {
            const double z = .5 * (result.rdm1(p, q) + result.rdm1(q, p));
            if (!std::isfinite(z))
            {
                throw std::invalid_argument("Nonfinite CCSD one-body density");
            }
            result.rdm1(p, q) = z;
            result.rdm1(q, p) = z;
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < (p == q ? r + 1 : n); ++s)
                {
                    const double value = .5 * (result.rdm2(p, q, r, s) + result.rdm2(q, p, s, r));
                    if (!std::isfinite(value))
                    {
                        throw std::invalid_argument("Nonfinite CCSD two-body density");
                    }
                    result.rdm2(p, q, r, s) = value;
                    result.rdm2(q, p, s, r) = value;
                }
            }
        }
    }
}
} // namespace

CCSDDensityResult CcsdLambda::density(const Matrix& coefficients, int frozen) const
{
    if (frozen < 0 || coefficients.shape(1) != static_cast<std::size_t>(n_) + frozen || (!t_.trivial && !evaluated_))
    {
        throw std::invalid_argument("CCSD density requires the evaluated Lambda state and full MO coefficients");
    }
    const auto m = coefficients.shape(1);
    Matrix d = xt::zeros<double>({m, m});
    Tensor gamma = xt::zeros<double>({m, m, m, m});
    Matrix bra = xt::transpose(coefficients);
    Matrix ket = bra;
    if (!t_.trivial)
    {
        // Include the singles similarity transform in the four MO-to-AO
        // factors. Creation and annihilation indices have opposite shifts.
        for (int i = 0; i < o_; ++i)
        {
            for (int a = 0; a < v_; ++a)
            {
                for (std::size_t p = 0; p < coefficients.shape(0); ++p)
                {
                    bra(frozen + o_ + a, p) -= t_.t1(i, a) * coefficients(p, frozen + i);
                    ket(frozen + i, p) += t_.t1(i, a) * coefficients(p, frozen + o_ + a);
                }
            }
        }
        for (int p = 0; p < n_; ++p)
        {
            for (int q = 0; q < n_; ++q)
            {
                d(frozen + p, frozen + q) = one_(p, q);
                for (int r = 0; r < n_; ++r)
                {
                    std::copy_n(&two_(p, q, r, 0), n_, &gamma(frozen + p, frozen + q, frozen + r, frozen));
                }
            }
        }
    }
    // Undo normal ordering before the shift. d is still the derivative
    // with respect to F'. Include all occupied columns, even frozen ones.
    for (int i = 0; i < o_ + frozen; ++i)
    {
        for (std::size_t p = 0; p < m; ++p)
        {
            for (std::size_t q = 0; q < m; ++q)
            {
                gamma(p, q, i, i) += 2 * d(p, q);
                gamma(i, i, p, q) += 2 * d(p, q);
                gamma(p, i, i, q) -= d(p, q);
                gamma(i, q, p, i) -= d(p, q);
            }
        }
        for (int j = 0; j < o_ + frozen; ++j)
        {
            gamma(i, i, j, j) += 4;
            gamma(i, j, j, i) -= 2;
        }
    }
    for (int i = 0; i < o_ + frozen; ++i)
    {
        d(i, i) += 2;
    }
    CCSDDensityResult result;
    result.e_corr = t_.e_corr;
    result.e_tot = t_.e_scf + t_.e_corr;
    Matrix tmp = xt::linalg::dot(d, ket);
    result.rdm1 = xt::linalg::dot(xt::transpose(bra), tmp);
    result.rdm2 = ao2mo_block(gamma, bra, ket, bra, ket);

    hermitize(result);
    return result;
}
} // namespace ATV::cpu::scf::internal
