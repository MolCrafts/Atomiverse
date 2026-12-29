/// @file cpu/scf/g0w0.cpp
/// @brief Spectral (frequency-exact) closed-shell G0W0 on an RHF reference.
///
/// Screening is direct RPA (dRPA): Casida A/B with α_hf = 0 (Coulomb-only
/// coupling). Transition densities ρ_s,pq = Σ_ia √2 (X+Y)_ia^s (ia|pq) use the
/// convention (RPA norms XᵀX−YᵀY = 1 ⇒ factor √2 on a ½-normed closed-shell
/// amplitude). Diagonal self-energy Σ_c(ω) is the spectral sum over RPA poles;
/// the QP equation
///   ω = ε_p + Re Σ_c(ω) + v_x,p − v_mf,p
/// is solved for its strongest root or linearized at ε_p. RHF exchange cancels.

#include "atomiverse/cpu/scf/g0w0.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/quasiparticle_root.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{

namespace
{
// Return the quasiparticle energy [Hartree] and dimensionless Z at the RHF energy.
std::pair<double, double> linearized_level(int p, int n_occ, const RealVector& eps_raw, const auto& omega,
                                           const RealMatrix& tdm)
{
    // Re[1/(d ± iη)] and its derivative share one reciprocal.
    // Accumulate all modes in O(n_mo * nov) per orbital without storing poles.
    constexpr double eta = 1e-8; // Hartree
    constexpr double eta2 = eta * eta;
    const double ep = eps_raw(p);
    const int nov = static_cast<int>(omega.size());
    const int n_mo = static_cast<int>(eps_raw.size());
    double sigma = 0.0;
    double derivative = 0.0;
    for (int s = 0; s < nov; ++s)
    {
        for (int m = 0; m < n_mo; ++m)
        {
            const double d = ep - eps_raw(m) + (m < n_occ ? omega(s) : -omega(s));
            const double inverse = 1.0 / (d * d + eta2);
            const double weight = tdm(m, s) * tdm(m, s) * inverse;
            sigma += weight * d;
            derivative += weight * (eta2 - d * d) * inverse;
        }
    }
    if (!std::isfinite(sigma) || !std::isfinite(derivative) || derivative == 1.0)
        throw std::runtime_error("G0W0::run: nonfinite or singular self-energy linearization");
    const double z = 1.0 / (1.0 - derivative);
    const double energy = ep + z * sigma;
    if (!std::isfinite(z) || !std::isfinite(energy))
        throw std::runtime_error("G0W0::run: nonfinite linearized quasiparticle result");
    return {energy, z};
}
} // namespace

template <typename Method>
G0W0<Method>::G0W0(const Method& mf, bool linearized) : mf_(&mf), linearized_(linearized)
{
}

template <typename Method>
G0W0Result G0W0<Method>::run() const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("G0W0::run: no SCF result — call calc_energy(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    if (!det.restricted() || det.generalized())
        throw std::runtime_error("G0W0::run: closed-shell RHF reference required (no fallback)");

    using Spin = SlaterDeterminant::Spin;
    const RealMatrix& C = det.coefficients(Spin::alpha);
    const RealVector& eps_raw = det.orbital_energies(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    if (n_mo != static_cast<int>(eps_raw.size()))
        throw std::runtime_error("G0W0::run: MO dimension mismatch");

    // Occupations: integer f=1 columns.
    int n_occ = 0;
    for (int p = 0; p < n_mo; ++p)
    {
        const double f = det.occupations(Spin::alpha)(static_cast<std::size_t>(p));
        if (f == 1.0)
        {
            ++n_occ;
        }
        else if (f != 0.0)
        {
            throw std::invalid_argument("G0W0::run: fractional occupation — integer occupations only");
        }
    }
    const int n_vir = n_mo - n_occ;
    if (n_occ < 1 || n_vir < 1)
    {
        throw std::invalid_argument("G0W0::run: need at least one occupied and one virtual orbital "
                                    "(no fallback)");
    }

    // Coulomb-only singlet Casida reduction. A-B = D is diagonal. Reuse the
    // full MO integrals needed below for sqrt(D) [D + 4(ia|jb)] sqrt(D),
    // without forming exchange or X-Y.
    const auto pack = mf.integral_view_();
    auto eri = pack.ERI.size() ? ao2mo_full(pack.ERI, C, n_mo) : ao2mo_full(pack.eri_working(), C, n_mo);
    const int nov = n_occ * n_vir;
    RealVector scale = RealVector::from_shape({static_cast<std::size_t>(nov)});
    for (int u = 0; u < nov; ++u)
    {
        const double gap = eps_raw(n_occ + u % n_vir) - eps_raw(u / n_vir);
        if (!(gap > 1e-10))
            throw std::runtime_error("G0W0::run: nonpositive dRPA gap");
        scale(u) = std::sqrt(gap);
    }
    RealMatrix casida = RealMatrix::from_shape({static_cast<std::size_t>(nov), static_cast<std::size_t>(nov)});
    for (int v = 0; v < nov; ++v)
    {
        for (int u = 0; u <= v; ++u)
        {
            const double coupling = eri(u / n_vir, n_occ + u % n_vir, v / n_vir, n_occ + v % n_vir);
            casida(u, v) = casida(v, u) = 4 * scale(u) * coupling * scale(v);
        }
        const double gap = scale(v) * scale(v);
        casida(v, v) += gap * gap;
    }
    auto [Om, modes] = xt::linalg::eigh(casida);
    // Scale each eigenvector in place to sqrt(2) (X+Y).
    for (int s = 0; s < nov; ++s)
    {
        if (!(Om(s) > 1e-10))
            throw std::runtime_error("G0W0::run: zero or imaginary dRPA pole");
        Om(s) = std::sqrt(Om(s));
        const double norm = std::sqrt(2.0 / Om(s));
        for (int u = 0; u < nov; ++u)
            modes(u, s) *= norm * scale(u);
    }

    G0W0Result out;
    out.n_occ = n_occ;
    out.mf_energy_ha.assign(eps_raw.begin(), eps_raw.end());
    out.qp_energy_ha = out.mf_energy_ha;
    out.converged = true;
    if (linearized_)
        out.z_factors.emplace(out.mf_energy_ha.size());
    // (ia|pm) = (ia|mp). Contract only m >= p and save each off-diagonal
    // result in the redundant lower triangle of the MO tensor. Once Casida
    // is built, its OV index can serve as the pole index in those slots.
    RealMatrix pairs = RealMatrix::from_shape({static_cast<std::size_t>(n_mo), static_cast<std::size_t>(nov)});
    RealMatrix tdm = RealMatrix::from_shape({static_cast<std::size_t>(n_mo), static_cast<std::size_t>(nov)});
    for (int p = 0; p < n_mo; ++p)
    {
        for (int u = 0; u < nov; ++u)
        {
            const int i = u / n_vir;
            const int a = n_occ + u % n_vir;
            for (int m = 0; m < p; ++m)
                tdm(m, u) = eri(i, a, p, m);
            for (int m = p; m < n_mo; ++m)
                pairs(m, u) = eri(i, a, p, m);
        }
        linalg::internal::gemm('N', 'N', n_mo - p, nov, nov, 1.0, pairs.data() + p, n_mo, modes.data(), nov, 0.0,
                               tdm.data() + p, n_mo);
        for (int s = 0; s < nov; ++s)
        {
            for (int m = p + 1; m < n_mo; ++m)
                eri(s / n_vir, n_occ + s % n_vir, m, p) = tdm(m, s);
        }
        if (linearized_)
        {
            const auto [energy, z] = linearized_level(p, n_occ, eps_raw, Om, tdm);
            (*out.z_factors)[static_cast<std::size_t>(p)] = z;
            out.qp_energy_ha[static_cast<std::size_t>(p)] = energy;
            continue;
        }
        std::vector<internal::SelfEnergyPole> poles;
        poles.reserve(static_cast<std::size_t>(n_mo) * nov);
        for (int s = 0; s < nov; ++s)
        {
            for (int m = 0; m < n_mo; ++m)
                poles.push_back({eps_raw(m) + (m < n_occ ? -Om(s) : Om(s)), tdm(m, s) * tdm(m, s)});
        }
        // The exact exchange cancels against that of the mean field.
        out.converged &=
            internal::solve_quasiparticle(eps_raw(p), std::move(poles), out.qp_energy_ha[static_cast<std::size_t>(p)]);
    }

    const int homo = n_occ - 1;
    const int lumo = n_occ;
    const double e_h = out.qp_energy_ha[static_cast<std::size_t>(homo)];
    const double e_l = out.qp_energy_ha[static_cast<std::size_t>(lumo)];
    out.ip_ev = -e_h * units::kHartreeInEv;
    out.ea_ev = e_l * units::kHartreeInEv;
    out.gap_ev = (e_l - e_h) * units::kHartreeInEv;
    return out;
}

template class G0W0<RHF>;

} // namespace ATV::cpu::scf
