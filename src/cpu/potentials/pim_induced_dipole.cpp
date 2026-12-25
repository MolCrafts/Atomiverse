/// @file src/cpu/potentials/pim_induced_dipole.cpp
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/potentials/internal/pim.h"

namespace ATV {
namespace cpu {
using potentials::internal::pim_damping;

PimInducedDipole::PimInducedDipole(double cutoff_,
                                   std::vector<double> alpha_by_type_,
                                   double thole_a_, double pol_tol_,
                                   int pol_max_iter_)
    : cutoff(cutoff_), thole_a(thole_a_), pol_tol(pol_tol_),
      pol_max_iter(pol_max_iter_), alpha_by_type(std::move(alpha_by_type_)) {
    potentials::internal::validate_pim(cutoff, alpha_by_type, thole_a, pol_tol,
                                       pol_max_iter);
}

double PimInducedDipole::alpha_of(int type) const {
    if (type < 0 || static_cast<std::size_t>(type) >= alpha_by_type.size())
        return 0.0;
    return alpha_by_type[static_cast<std::size_t>(type)];
}

void PimInducedDipole::build(const BuildContext& ctx) {
    // Match Frame::grow's initial allocation for small, growing systems.
    const auto capacity =
        static_cast<std::size_t>(std::max(64, ctx.frame.capacity()));
    alpha_.resize(capacity);
    inv_root_.resize(capacity);
    e_perm_.resize(3 * capacity);
    next_mu_.reserve(3 * capacity);
    last_mu_.reserve(3 * capacity);
}

void PimInducedDipole::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const int n = f.nlocal();
    if (n <= 0) {
        e_pol_ = 0;
        last_mu_.clear();
        mu_guess.clear();
        last_pol_iters_ = 0;
        last_pol_converged_ = true;
        return;
    }

    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const auto charge = f.span(kAtom_charge);
    const auto type = f.span(kAtom_type);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const auto count = static_cast<std::size_t>(n);
    if (count > alpha_.size())
        throw std::runtime_error("PimInducedDipole: rebuild after growing the "
                                 "Frame beyond the SCC workspace");
    const double a3 = thole_a * thole_a * thole_a;
    bool any_pol = false;
    for (int i = 0; i < n; ++i) {
        const double ai = alpha_of(static_cast<int>(type[i]));
        alpha_[i] = ai;
        inv_root_[i] = ai > 0 ? 1 / std::sqrt(ai) : 0;
        any_pol |= ai > 0;
    }

    if (!any_pol) {
        e_pol_ = 0;
        last_mu_.assign(3 * count, 0.0);
        mu_guess.clear();
        last_pol_iters_ = 0;
        last_pol_converged_ = true;
        return;
    }

    const double rc2 = cutoff * cutoff;
    const double k = ctx.runtime.units.coulomb_constant();

    // Permanent field E^perm [e/Å²] (Gaussian electrostatics, damped).
    std::fill_n(e_perm_.begin(), 3 * count, 0.0);
    for (int i = 0; i < n; ++i) {
        if (alpha_[i] == 0)
            continue;
        for (int j = 0; j < n; ++j) {
            if (i == j)
                continue;
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];
            f.box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || !(r2 > 0.0))
                continue;
            const double r = std::sqrt(r2);
            const auto d =
                pim_damping(r, a3 * inv_root_[i] * inv_root_[j], tt_b);
            const double fac = d.l3 * d.f3 * charge[j] / (r2 * r);
            e_perm_[static_cast<std::size_t>(3 * i + 0)] += fac * dx;
            e_perm_[static_cast<std::size_t>(3 * i + 1)] += fac * dy;
            e_perm_[static_cast<std::size_t>(3 * i + 2)] += fac * dz;
        }
    }

    // SCC: μ = α (E^perm + T·μ) — warm-started from mu_guess when supplied
    // (extended-Lagrangian / predictor owners), cold from μ = 0 otherwise.
    if (mu_guess.size() == 3 * count) {
        last_mu_ = mu_guess;
    } else {
        last_mu_.assign(3 * count, 0.0);
    }
    mu_guess.clear();
    next_mu_.resize(3 * count);

    int it = 0;
    bool ok = false;
    for (; it < pol_max_iter; ++it) {
        std::copy_n(e_perm_.begin(), 3 * count, next_mu_.begin());

        // Accumulate the field in the next dipole buffer, then scale by α.
        for (int i = 0; i < n; ++i) {
            const double ai = alpha_[i];
            if (!(ai > 0.0))
                continue;
            for (int j = 0; j < n; ++j) {
                if (i == j)
                    continue;
                const double aj = alpha_[j];
                if (!(aj > 0.0))
                    continue;
                double dx = x[i] - x[j];
                double dy = y[i] - y[j];
                double dz = z[i] - z[j];
                f.box.min_image(dx, dy, dz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rc2 || !(r2 > 0.0))
                    continue;
                const double r = std::sqrt(r2);
                const double r3 = r2 * r;
                const double r5 = r3 * r2;
                const auto d =
                    pim_damping(r, a3 * inv_root_[i] * inv_root_[j], tt_b);
                const double f3 = d.l3 * d.f3 / r3;
                const double f5 = d.l5 * d.f5 / r5;
                const double* muj = last_mu_.data() + 3 * j;
                const double mdotr = muj[0] * dx + muj[1] * dy + muj[2] * dz;
                next_mu_[static_cast<std::size_t>(3 * i + 0)] +=
                    3.0 * f5 * mdotr * dx - f3 * muj[0];
                next_mu_[static_cast<std::size_t>(3 * i + 1)] +=
                    3.0 * f5 * mdotr * dy - f3 * muj[1];
                next_mu_[static_cast<std::size_t>(3 * i + 2)] +=
                    3.0 * f5 * mdotr * dz - f3 * muj[2];
            }
        }

        double dmax = 0.0;
        for (int i = 0; i < n; ++i) {
            const double ai = alpha_[i];
            for (int c = 0; c < 3; ++c) {
                const auto idx = static_cast<std::size_t>(3 * i + c);
                next_mu_[idx] *= ai;
                const double delta = std::abs(next_mu_[idx] - last_mu_[idx]);
                if (!std::isfinite(delta)) {
                    last_pol_iters_ = it + 1;
                    last_pol_converged_ = false;
                    throw std::runtime_error(
                        "PimInducedDipole: nonfinite SCC update");
                }
                dmax = std::max(dmax, delta);
            }
        }
        last_mu_.swap(next_mu_);
        if (dmax < pol_tol) {
            ok = true;
            ++it;
            break;
        }
    }
    last_pol_iters_ = it;
    last_pol_converged_ = ok;
    if (!ok)
        throw std::runtime_error(
            "PimInducedDipole: induced-dipole SCC did not converge");

    // E_pol = −½ Σ μ · E^perm  [eV]
    double e = 0.0;
    for (int i = 0; i < n; ++i) {
        e -= 0.5
             * (last_mu_[static_cast<std::size_t>(3 * i + 0)]
                    * e_perm_[static_cast<std::size_t>(3 * i + 0)]
                + last_mu_[static_cast<std::size_t>(3 * i + 1)]
                      * e_perm_[static_cast<std::size_t>(3 * i + 1)]
                + last_mu_[static_cast<std::size_t>(3 * i + 2)]
                      * e_perm_[static_cast<std::size_t>(3 * i + 2)]);
    }
    e_pol_ = k * e;
    f.meta.get(kEnergy) += e_pol_;
    // Polarization is a pair term (LAMMPS `epair`, as in pair amoeba).
    f.meta.get(kEnergyPair) += e_pol_;

    if (!ctx.forces_requested && !ctx.stress_requested)
        return;

    // Hellmann–Feynman forces at fixed μ:
    //   F_i = q_i E_i^μ + (μ_i · ∇) E_i^{q+μ}
    // excluding permanent charge–charge (q_i E_i^q).
    //
    // Configurational virial (Newton-pair form over the same per-pair
    // forces): W = ½ Σ_{i≠j} r_ij ⊗ f_ij, accumulated in Voigt order
    // xx yy zz xy xz yz [eV] into frame.meta kStress — LAMMPS sign
    // (positive trace ⇔ compressive), same convention as PairCoulCut/EAM.
    // Barostats (NoseHooverNH, PR-NPT, Berendsen, NPH) read this trace,
    // so PIM under NPT barostats on the full polarization pressure.
    double v_xx = 0, v_yy = 0, v_zz = 0, v_xy = 0, v_xz = 0, v_yz = 0;
    for (int i = 0; i < n; ++i) {
        const double qi = charge[i];
        const double* mui = last_mu_.data() + 3 * i;
        double fix = 0, fiy = 0, fiz = 0;

        for (int j = 0; j < n; ++j) {
            if (i == j)
                continue;
            const double qj = charge[j];
            if (alpha_[i] == 0 && alpha_[j] == 0)
                continue;
            const double* muj = last_mu_.data() + 3 * j;

            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];
            f.box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || !(r2 > 0.0))
                continue;
            const double r = std::sqrt(r2);
            const double r3 = r2 * r;
            const double r5 = r3 * r2;
            const double r7 = r5 * r2;

            // Differentiate A (qj mi·r - qi mj·r - mi·mj) + B (mi·r)(mj·r).
            // The pure Thole identities for A'/r and B'/r require a
            // product rule when the two TT factors differ.
            const auto d =
                pim_damping(r, a3 * inv_root_[i] * inv_root_[j], tt_b);
            const double A = d.l3 * d.f3 / r3;
            const double B = 3 * d.l5 * d.f5 / r5;
            const double dA = -3 * d.l5 * d.f3 / r5 + d.l3 * d.df3 / (r3 * r);
            const double dB =
                -15 * d.l7 * d.f5 / r7 + 3 * d.l5 * d.df5 / (r5 * r);
            const double u = mui[0] * dx + mui[1] * dy + mui[2] * dz;
            const double v = muj[0] * dx + muj[1] * dy + muj[2] * dz;
            const double dot =
                mui[0] * muj[0] + mui[1] * muj[1] + mui[2] * muj[2];
            const double radial = dA * (qj * u - qi * v - dot) + dB * u * v;
            const double ci = A * qj + B * v;
            const double cj = B * u - A * qi;
            const double fpx = ci * mui[0] + cj * muj[0] + radial * dx;
            const double fpy = ci * mui[1] + cj * muj[1] + radial * dy;
            const double fpz = ci * mui[2] + cj * muj[2] + radial * dz;

            fix += fpx;
            fiy += fpy;
            fiz += fpz;

            // ½ r_ij ⊗ f_ij per ordered-pair visit (each unordered pair is
            // visited twice with equal contribution).
            v_xx += 0.5 * dx * fpx;
            v_yy += 0.5 * dy * fpy;
            v_zz += 0.5 * dz * fpz;
            v_xy += 0.5 * dx * fpy;
            v_xz += 0.5 * dx * fpz;
            v_yz += 0.5 * dy * fpz;
        }

        // Convert Gaussian force (e²/Å²) → eV/Å
        if (ctx.forces_requested) {
            fx[i] += k * fix;
            fy[i] += k * fiy;
            fz[i] += k * fiz;
        }
    }

    // Convert Gaussian virial (e²/Å) → eV, publish to the shared stress meta.
    if (ctx.stress_requested) {
        f.meta.get(kStress)[0] += k * v_xx;
        f.meta.get(kStress)[1] += k * v_yy;
        f.meta.get(kStress)[2] += k * v_zz;
        f.meta.get(kStress)[3] += k * v_xy;
        f.meta.get(kStress)[4] += k * v_xz;
        f.meta.get(kStress)[5] += k * v_yz;
    }
}

} // namespace cpu
} // namespace ATV
