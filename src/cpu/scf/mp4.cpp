/// @file cpu/scf/mp4.cpp
/// @brief Closed-shell canonical MP4(SDTQ) (spatial amplitude form).

#include "atomiverse/cpu/scf/mp4.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"
#include "atomiverse/cpu/scf/internal/mp4_pack.h"

#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf
{

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
MP4Result mp4_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha, int n_frozen)
{
    using Spin = SlaterDeterminant::Spin;
    if (ints.ERI.size() == 0)
    {
        throw std::invalid_argument("mp4_energy: ERI is not materialized; call "
                                    "internal::IntegralWorkspace{..., "
                                    "compute_eri=true}.");
    }
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
    {
        throw std::invalid_argument("mp4_energy: closed-shell reference only (n_alpha must equal "
                                    "n_beta).");
    }
    if (det.generalized())
    {
        throw std::invalid_argument("mp4_energy: GHF (spinor) reference is not supported.");
    }

    const auto& C = det.coefficients(Spin::alpha);
    const int n_occ = det.n_electrons(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_vir = n_mo - n_occ;

    if (n_frozen < 0 || n_frozen > n_occ)
    {
        throw std::invalid_argument("mp4_energy: n_frozen must satisfy 0 <= n_frozen <= n_occ.");
    }
    MP4Result result;
    result.frozen = n_frozen;
    result.e_tot = e_scf_ha;
    if (n_vir == 0 || n_frozen == n_occ)
    {
        return result;
    }

    // All double and triple denominators are sums of these negative gaps.
    const auto& eps = det.orbital_energies(Spin::alpha);
    for (int i = n_frozen; i < n_occ; ++i)
    {
        for (int a = n_occ; a < n_mo; ++a)
        {
            const double gap = eps(i) - eps(a);
            if (!std::isfinite(3 * gap) || gap >= 0)
                throw std::invalid_argument("mp4_energy: expected finite negative orbital-energy denominators.");
        }
    }

    CcsdSpatialCycle cycle(ints, det, e_scf_ha, 0, false, n_frozen);
    result.e_corr_mp2 = cycle.energy();
    // With zero singles and canonical F_vo, the triples moment is linear
    // in first-order doubles. Its square gives just the fourth-order term.
    result.e_corr_t = cycle.triples();

    // Hirata et al., JCP 120, 2581 (2004), Eqs. 35–36 at T1=0, T2=x t.
    // The Jacobi doubles B(x)=t+x b+x² q are exactly quadratic. Save B(+1)
    // before reusing the workspace. Neither update accepts the amplitudes.
    cycle.update();
    const auto plus = cycle.t2new;
    for (std::size_t k = 0; k < cycle.t1new.size(); ++k)
    {
        const double s = cycle.t1new.data()[k];
        result.e_corr_s += 2 * cycle.eia.data()[k] * s * s;
    }
    for (double& value : cycle.t2)
        value = -value;
    cycle.update();
    const auto& minus = cycle.t2new;
    for (double& value : cycle.t2)
        value = -value;

    // Complementary double denominators add, so the second-order
    // quadruples are T2²/2. The quadratic numerator projected on doubles
    // is W T2²/2 − E(2) T2, including the normalization subtraction.
    const int o = cycle.no;
    for (int i = 0; i < o; ++i)
    {
        for (int j = 0; j < o; ++j)
        {
            for (int a = 0; a < cycle.nv; ++a)
            {
                for (int b = 0; b < cycle.nv; ++b)
                {
                    const double direct = 0.5 * (plus(i, j, a, b) - minus(i, j, a, b));
                    const double exchange = 0.5 * (plus(i, j, b, a) - minus(i, j, b, a));
                    const double q = 0.5 * (plus(i, j, a, b) + minus(i, j, a, b)) - cycle.t2(i, j, a, b);
                    const double weight = 2 * cycle.eri(i, o + a, j, o + b) - cycle.eri(i, o + b, j, o + a);
                    result.e_corr_mp3 += weight * direct;
                    result.e_corr_d += cycle.eijab(i, j, a, b) * direct * (2 * direct - exchange);
                    result.e_corr_q += weight * q;
                }
            }
        }
    }
    result.e_corr_mp4 = result.e_corr_s + result.e_corr_d + result.e_corr_t + result.e_corr_q;
    result.e_corr = result.e_corr_mp2 + result.e_corr_mp3 + result.e_corr_mp4;
    result.e_tot += result.e_corr;
    if (!std::isfinite(result.e_tot))
        throw std::invalid_argument("mp4_energy: nonfinite total energy.");
    return result;
}

} // namespace ATV::cpu::scf
