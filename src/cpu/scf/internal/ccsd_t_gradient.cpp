#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"

#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
// The normal-ordered Lagrangian uses F and (pq|rs) as independent
// variables. Undo the reference contractions in the full MO density
// before adding the explicit derivatives of (T). The orbital solve
// supplies the entire mixed block of the relaxed Fock derivative.
GradientResult ccsd_t_gradient(const Frame& frame, const IntegralView& pack, const SlaterDeterminant& det,
                               CCSDDensityResult density, const TriplesResponse& response, double total_ha)
{
    const SpinOrbitals orbitals(det, SlaterDeterminant::Spin::alpha);
    const int n = orbitals.nmo;
    const int o = orbitals.nocc;
    auto& d = density.rdm1;
    auto& gamma = density.rdm2;
    for (int i = 0; i < o; ++i)
    {
        d(i, i) -= 2;
        for (int j = 0; j < o; ++j)
        {
            gamma(i, i, j, j) -= 4;
            gamma(i, j, j, i) += 2;
        }
    }
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            const double x = d(p, q);
            for (int i = 0; i < o; ++i)
            {
                gamma(p, q, i, i) -= 2 * x;
                gamma(i, i, p, q) -= 2 * x;
                gamma(p, i, i, q) += x;
                gamma(i, q, p, i) += x;
            }
            d(p, q) = (p < o) == (q < o) ? x + .5 * (response.fock(p, q) + response.fock(q, p)) : 0.;
        }
    }
    // Gamma = 2 dL/d(pq|rs). Average within pairs and across them
    // before the AO transform so a single shell quartet suffices.
    gamma.plus_assign(2. * response.integral);
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q <= p; ++q)
        {
            for (int r = 0; r <= p; ++r)
            {
                for (int s = 0; s <= (r == p ? q : r); ++s)
                {
                    const double g =
                        .125 * (gamma(p, q, r, s) + gamma(q, p, r, s) + gamma(p, q, s, r) + gamma(q, p, s, r) +
                                gamma(r, s, p, q) + gamma(s, r, p, q) + gamma(r, s, q, p) + gamma(s, r, q, p));
                    gamma(p, q, r, s) = gamma(q, p, r, s) = gamma(p, q, s, r) = gamma(q, p, s, r) = g;
                    gamma(r, s, p, q) = gamma(s, r, p, q) = gamma(r, s, q, p) = gamma(s, r, q, p) = g;
                }
            }
        }
    }
    const xt::xtensor<double, 2> ct = xt::transpose(orbitals.C);
    return restricted_gradient(frame, pack, det, orbitals, d, ao2mo_block(gamma, ct, ct, ct, ct), total_ha);
}
} // namespace ATV::cpu::scf::internal
