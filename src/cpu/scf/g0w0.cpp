/// @file cpu/scf/g0w0.cpp
/// @brief Spectral (frequency-exact) closed-shell G0W0 on an RHF reference.
///
/// Screening is direct RPA (dRPA): Casida A/B with α_hf = 0 (Coulomb-only
/// coupling). Transition densities ρ_s,pq = Σ_ia √2 (X+Y)_ia^s (ia|pq) follow
/// the PySCF `gw.gw_exact` convention (ATV RPA norms XᵀX−YᵀY = 1 ⇒ factor √2
/// replaces PySCF's 2× on a ½-normed closed-shell amplitude). Diagonal
/// self-energy Σ_c(ω) is the spectral sum over RPA poles; the QP equation
///   ω = ε_p + Re Σ_c(ω) + v_x,p − v_mf,p
/// is solved by secant iteration (for pure HF, v_x − v_mf cancels to ~0).

#include "atomiverse/cpu/scf/g0w0.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace {

constexpr double kEta = 1e-8;    ///< Spectral broadening [Hartree].
constexpr double kQpeTol = 1e-8; ///< QP residual on ω [Hartree].
constexpr int kQpeMaxIter = 100;

/// Solve the diagonal QP equation. RHF exchange cancels exactly against
/// the exchange part of the mean field.
bool solve_qp(double ep, std::size_t n_occ, const RealVector& eps,
              const RealVector& Om, const RealMatrix& tdm, double& root) {
    const auto residual = [&](double w) {
        double sigma = 0.0;
        for (std::size_t s = 0; s < Om.size(); ++s) {
            for (std::size_t m = 0; m < eps.size(); ++m) {
                const double d = w + (m < n_occ ? Om(s) : -Om(s)) - eps(m);
                const double t = tdm(m, s);
                sigma += t * t * d / (d * d + kEta * kEta);
            }
        }
        return w - ep - sigma;
    };

    // Near satellite poles finite-difference Newton can select a different
    // root. Match GWExact's derivative-free scipy.optimize.newton seed and
    // point ordering, checking the residual even on the last update.
    double a = ep;
    double b = ep * (1.0 + 1e-4) + (ep >= 0 ? 1e-4 : -1e-4);
    double fa = residual(a);
    double fb = residual(b);
    if (std::abs(fb) < std::abs(fa)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }
    for (int it = 0; it < kQpeMaxIter; ++it) {
        if (!std::isfinite(fa) || !std::isfinite(fb) || fa == fb)
            return false;
        // Divide by the larger residual to keep the ratio bounded.
        const bool use_b = std::abs(fb) > std::abs(fa);
        const double ratio = use_b ? fa / fb : fb / fa;
        root = ((use_b ? a : b) - ratio * (use_b ? b : a)) / (1.0 - ratio);
        const double f = residual(root);
        if (std::abs(root - b) <= kQpeTol && std::abs(f) < kQpeTol)
            return true;
        a = b;
        fa = fb;
        b = root;
        fb = f;
    }
    return false;
}

} // namespace

template <typename Method>
G0W0<Method>::G0W0(const Method& mf) : mf_(&mf) {}

template <typename Method>
G0W0Result G0W0<Method>::run() const {
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error(
            "G0W0::run: no SCF result — call run(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    if (!det.restricted() || det.generalized())
        throw std::runtime_error(
            "G0W0::run: closed-shell RHF reference required (no fallback)");

    const internal::IntegralView pack = mf.integral_view_();
    xt::xtensor<double, 4> working;
    if (pack.ERI.size() == 0)
        working = pack.eri_working();
    const auto& eri_ao = pack.ERI.size() ? pack.ERI : working;

    using Spin = SlaterDeterminant::Spin;
    const RealMatrix& C = det.coefficients(Spin::alpha);
    const RealVector& eps_raw = det.orbital_energies(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    if (n_mo != static_cast<int>(eps_raw.size()))
        throw std::runtime_error("G0W0::run: MO dimension mismatch");

    // Occupations: integer f=1 columns.
    int n_occ = 0;
    for (int p = 0; p < n_mo; ++p) {
        const double f =
            det.occupations(Spin::alpha)(static_cast<std::size_t>(p));
        if (f == 1.0)
            ++n_occ;
        else if (f != 0.0)
            throw std::invalid_argument(
                "G0W0::run: fractional occupation — integer occupations only");
    }
    const int n_vir = n_mo - n_occ;
    if (n_occ < 1 || n_vir < 1)
        throw std::invalid_argument(
            "G0W0::run: need at least one occupied and one virtual orbital "
            "(no fallback)");

    // Coulomb-only singlet Casida reduction (PySCF CasidaTDDFT.gen_vind).
    // A-B = D is diagonal. Reuse the full MO integrals needed below for
    // sqrt(D) [D + 4(ia|jb)] sqrt(D), without forming exchange or X-Y.
    auto eri = ao2mo_full(eri_ao, C, n_mo);
    const int nov = n_occ * n_vir;
    RealVector scale = RealVector::from_shape({nov});
    for (int u = 0; u < nov; ++u) {
        const double gap = eps_raw(n_occ + u % n_vir) - eps_raw(u / n_vir);
        if (!(gap > 1e-10))
            throw std::runtime_error("G0W0::run: nonpositive dRPA gap");
        scale(u) = std::sqrt(gap);
    }
    RealMatrix casida = RealMatrix::from_shape({nov, nov});
    for (int v = 0; v < nov; ++v) {
        for (int u = 0; u <= v; ++u) {
            const double coupling =
                eri(u / n_vir, n_occ + u % n_vir, v / n_vir, n_occ + v % n_vir);
            casida(u, v) = casida(v, u) = 4 * scale(u) * coupling * scale(v);
        }
        const double gap = scale(v) * scale(v);
        casida(v, v) += gap * gap;
    }
    auto [Om, modes] = xt::linalg::eigh(casida);
    // Scale each eigenvector in place to sqrt(2) (X+Y).
    for (int s = 0; s < nov; ++s) {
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
    // (ia|pm) = (ia|mp). Contract only m >= p and save each off-diagonal
    // result in the redundant lower triangle of the MO tensor. Once Casida
    // is built, its OV index can serve as the pole index in those slots.
    RealMatrix pairs = RealMatrix::from_shape({n_mo, nov});
    RealMatrix tdm = RealMatrix::from_shape({n_mo, nov});
    for (int p = 0; p < n_mo; ++p) {
        for (int u = 0; u < nov; ++u) {
            const int i = u / n_vir, a = n_occ + u % n_vir;
            for (int m = 0; m < p; ++m)
                tdm(m, u) = eri(i, a, p, m);
            for (int m = p; m < n_mo; ++m)
                pairs(m, u) = eri(i, a, p, m);
        }
        linalg::internal::gemm('N', 'N', n_mo - p, nov, nov, 1.0,
                               pairs.data() + p, n_mo, modes.data(), nov, 0.0,
                               tdm.data() + p, n_mo);
        for (int s = 0; s < nov; ++s)
            for (int m = p + 1; m < n_mo; ++m)
                eri(s / n_vir, n_occ + s % n_vir, m, p) = tdm(m, s);
        if (!solve_qp(eps_raw(p), n_occ, eps_raw, Om, tdm,
                      out.qp_energy_ha[static_cast<std::size_t>(p)]))
            out.converged = false;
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

} // namespace scf
} // namespace cpu
} // namespace ATV
