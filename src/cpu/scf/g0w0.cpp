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
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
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
                const double t = tdm(s, m);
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

    // dRPA screening of W (α_hf = 0 Casida matrices).
    const internal::OrbitalHessian hess{det, eri_ao};
    if (hess.n_occ() != n_occ || hess.n_virt() != n_vir)
        throw std::runtime_error("G0W0::run: Hessian occupation mismatch");

    // Shared dRPA Hermitian reduction (α_hf = 0); G0W0 consumes Ω_s + X/Y.
    const internal::DirectRpaResult rpa =
        hess.direct_rpa(internal::Channel::singlet, /*alpha_hf=*/0.0);
    const RealVector& Om = rpa.omega;
    const RealMatrix z = std::sqrt(2.0) * (rpa.X + rpa.Y);
    const auto eri = ao2mo_full(eri_ao, C, n_mo);

    G0W0Result out;
    out.n_occ = n_occ;
    out.mf_energy_ha.assign(eps_raw.begin(), eps_raw.end());
    out.qp_energy_ha = out.mf_energy_ha;
    out.converged = true;
    // Contract one external orbital at a time. The two OV x MO blocks
    // replace the OV x MO x MO tensor and keep each pole scan contiguous.
    RealMatrix pairs = RealMatrix::from_shape({Om.size(), eps_raw.size()});
    for (int p = 0; p < n_mo; ++p) {
        for (int a = 0; a < n_vir; ++a)
            for (int i = 0; i < n_occ; ++i)
                for (int m = 0; m < n_mo; ++m)
                    pairs(a * n_occ + i, m) = eri(i, n_occ + a, p, m);
        const RealMatrix tdm = xt::linalg::dot(z, pairs);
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
