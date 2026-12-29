/// @file cpu/scf/internal/fitted_casci.cpp
/// @brief Coulomb-metric density fitting for a closed-shell frozen core.
#include "atomiverse/cpu/scf/internal/fitted_casci.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "exact_jk_contraction.h"

#include <limits>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{

CasciIntegrals fitted_casci(const IntegralView& ints, const xt::xtensor<double, 2>& coefficients, int core, int active,
                            const RealMatrix& pairs)
{
    using exact_jk_detail::pair_index;
    using linalg::internal::gemm;
    const int m = core + active;
    const int n = ints.n_ao_cart();
    const auto nn = static_cast<std::size_t>(n) * n;
    if (n <= 0 || pairs.shape(0) != nn || pairs.shape(1) == 0 || pairs.shape(1) > std::numeric_limits<int>::max())
        throw std::invalid_argument("CASCI: invalid fitted AO pair dimensions");
    const int nq = static_cast<int>(pairs.shape(1));
    const auto h = mo_hcore(ints.Hcore, coefficients, m);
    CasciIntegrals result{ints.V_nuc, xt::view(h, xt::range(core, m), xt::range(core, m)), {}};
    for (int i = 0; i < core; ++i)
        result.core += 2 * h(i, i);

    RealMatrix c = xt::view(coefficients, xt::all(), xt::range(0, m));
    if (ints.spherical())
        c = xt::linalg::dot(ints.c2s, c);
    if (c.shape(0) != static_cast<std::size_t>(n))
        throw std::invalid_argument("CASCI: inconsistent Cartesian orbital dimensions");

    // Coulomb metric (Weigend, PCCP 4, 4285, 2002): (pq|rs) = sum_P T_P,pq T_P,rs,
    // T_P = [I A]^T B_P [I A] = [X Y; Y^T Z]. Contracting 2 I I^T gives
    // 2 tr(X)^2 - ||X||^2 in the core and 2 tr(X) Z - Y^T Y in the active space.
    // This fits exchange even for RI-J orbitals. Cost O(nq (n^2 m + n m^2 + active^4)).
    const int packed = active * (active + 1) / 2;
    const auto npair = static_cast<std::size_t>(packed);
    RealMatrix z = RealMatrix::from_shape({npair, pairs.shape(1)});
    RealMatrix half = RealMatrix::from_shape({c.shape(0), c.shape(1)});
    RealMatrix t = RealMatrix::from_shape({c.shape(1), c.shape(1)});
    for (int p = 0; p < nq; ++p)
    {
        gemm('N', 'N', n, m, n, 1., pairs.data() + nn * p, n, c.data(), n, 0., half.data(), n);
        gemm('T', 'N', m, m, n, 1., c.data(), n, half.data(), n, 0., t.data(), m);
        double trace = 0.;
        double exchange = 0.;
        for (int i = 0; i < core; ++i)
        {
            trace += t(i, i);
            for (int j = 0; j < core; ++j)
                exchange += t(j, i) * t(j, i);
        }
        result.core += 2 * trace * trace - exchange;
        for (int a = 0; a < active; ++a)
        {
            for (int b = 0; b <= a; ++b)
            {
                const double value = t(core + a, core + b);
                z(pair_index(a, b), p) = value;
                double potential = 2 * trace * value;
                for (int i = 0; i < core; ++i)
                    potential -= t(i, core + a) * t(i, core + b);
                result.h(a, b) += potential;
                result.h(b, a) = result.h(a, b);
            }
        }
    }
    RealMatrix gram = RealMatrix::from_shape({npair, npair});
    gemm('N', 'T', packed, packed, nq, 1., z.data(), packed, z.data(), packed, 0., gram.data(), packed);
    const auto extent = static_cast<std::size_t>(active);
    result.g.resize({extent, extent, extent, extent});
    for (int a = 0; a < active; ++a)
    {
        for (int b = 0; b < active; ++b)
        {
            for (int i = 0; i < active; ++i)
            {
                for (int j = 0; j < active; ++j)
                    result.g(a, b, i, j) = gram(pair_index(a, b), pair_index(i, j));
            }
        }
    }
    return result;
}

} // namespace ATV::cpu::scf::internal
