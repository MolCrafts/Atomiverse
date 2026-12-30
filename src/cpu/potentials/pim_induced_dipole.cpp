/// @file src/cpu/potentials/pim_induced_dipole.cpp
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/induced_dipole.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/potentials/internal/pim.h"

namespace ATV::cpu
{
using potentials::internal::pim_damping;

PimInducedDipole::PimInducedDipole(double cutoff, std::vector<double> alpha_by_type)
    : cutoff_(cutoff), alpha_by_type_(std::move(alpha_by_type))
{
    potentials::internal::check_pim_model(cutoff_, alpha_by_type_);
}

void PimInducedDipole::build(const BuildContext& ctx)
{
    auto& atoms = ctx.frame.block("atoms");
    for (const auto& key : kAtomInducedDipole)
    {
        if (!atoms.contains(key.key))
            atoms.insert(key.key, kInducedDipoleColumn);
    }
    // Match Frame::grow's initial allocation for small, growing systems.
    const auto capacity = static_cast<std::size_t>(std::max(64, ctx.frame.capacity()));
    alpha_.resize(capacity);
    inv_root_.resize(capacity);
    e_perm_.resize(3 * capacity);
    next_mu_.reserve(3 * capacity);
    last_mu_.reserve(3 * capacity);
    tags_.reserve(capacity);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the pair loops of one solve, which share the row geometry
void PimInducedDipole::launch(const LaunchContext& ctx)
{
    e_pol_ = 0;
    last_pol_iters_ = 0;
    last_pol_converged_ = false;
    last_mu_.clear();
    tags_.clear();
    auto& f = ctx.frame;
    const int n = f.nlocal();
    if (n <= 0)
    {
        guess_.clear();
        last_pol_converged_ = true;
        return;
    }

    const auto* charge = std::as_const(f).span(kAtom_charge).data();
    const auto* type = std::as_const(f).span(kAtom_type).data();
    const auto* tags = std::as_const(f).span(kAtom_tag).data();
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const auto count = static_cast<std::size_t>(n);
    if (count > alpha_.size())
    {
        throw std::runtime_error("PimInducedDipole: rebuild after growing the "
                                 "Frame beyond the SCC workspace");
    }
    // Full rows let each thread write its own atoms only.
    NearestPairs pairs(ctx, NeighborListMode::Full, cutoff_, "PimInducedDipole");
    // A factor of zero turns either damping off in the kernel.
    const double thole_a = thole_a_.value_or(0);
    const double tt_b = tt_b_.value_or(0);
    const double a3 = thole_a * thole_a * thole_a;
    bool any_pol = false;
    for (int i = 0; i < n; ++i)
    {
        const auto site = potentials::internal::pim_site(type[i], alpha_by_type_.data(), alpha_by_type_.size());
        alpha_[i] = site.alpha;
        inv_root_[i] = site.inv_root;
        any_pol |= site.alpha > 0;
    }

    const auto publish = [&] {
        tags_.assign(tags, tags + count);
        for (std::size_t axis = 0; axis < kAtomInducedDipole.size(); ++axis)
        {
            auto* values = f.span(kAtomInducedDipole[axis]).data();
            for (std::size_t i = 0; i < count; ++i)
                values[i] = last_mu_[3 * i + axis];
        }
    };
    if (!any_pol)
    {
        last_mu_.assign(3 * count, 0.0);
        publish();
        guess_.clear();
        last_pol_converged_ = true;
        return;
    }

    pairs.keep_nearest(nearest_);
    const double rc2 = cutoff_ * cutoff_;
    const auto outside = [rc2](double r2) { return r2 >= rc2 || !(r2 > 0.0); };
    const double k = ctx.runtime.units.coulomb_constant();

    // Permanent field E^perm [e/Å²] (Gaussian electrostatics, damped).
    // The dipole tensor of each pair is kept: the SCC walks the same pairs at
    // the same positions in every iteration.
    std::fill_n(e_perm_.begin(), 3 * count, 0.0);
    tensor_.resize(pairs.list().neighbors.size());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        if (alpha_[i] == 0)
            continue;
        double* field = e_perm_.data() + 3 * std::ptrdiff_t{i};
        auto* tensor = tensor_.data() + pairs.list().firstneigh[i];
        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            if (outside(r2))
                return;
            const double r = std::sqrt(r2);
            const auto d = pim_damping(r, a3 * inv_root_[i] * inv_root_[j], tt_b);
            const double fac = d.l3 * d.f3 * charge[j] / (r2 * r);
            field[0] += fac * dx;
            field[1] += fac * dy;
            field[2] += fac * dz;
            if (alpha_[j] > 0.0)
            {
                const double r3 = r2 * r;
                *tensor++ = {d.l3 * d.f3 / r3, d.l5 * d.f5 / (r3 * r2)};
            }
        });
    }

    // SCC: μ = α (E^perm + T·μ) — warm-started from guess_ when supplied
    // (extended-Lagrangian / predictor owners), cold from μ = 0 otherwise.
    if (guess_.size() == 3 * count)
    {
        last_mu_ = guess_;
    }
    else
    {
        last_mu_.assign(3 * count, 0.0);
    }
    guess_.clear();
    next_mu_.resize(3 * count);

    int it = 0;
    bool ok = false;
    for (; it < max_iter_; ++it)
    {
        std::copy_n(e_perm_.begin(), 3 * count, next_mu_.begin());

        // Accumulate the field in the next dipole buffer, then scale by α.
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
        {
            const double ai = alpha_[i];
            if (!(ai > 0.0))
                continue;
            double* next = next_mu_.data() + 3 * std::ptrdiff_t{i};
            const auto* tensor = tensor_.data() + pairs.list().firstneigh[i];
            pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
                if (!(alpha_[j] > 0.0) || outside(r2))
                    return;
                const auto [f3, f5] = *tensor++;
                const double* muj = last_mu_.data() + 3 * std::ptrdiff_t{j};
                const double mdotr = muj[0] * dx + muj[1] * dy + muj[2] * dz;
                next[0] += 3.0 * f5 * mdotr * dx - f3 * muj[0];
                next[1] += 3.0 * f5 * mdotr * dy - f3 * muj[1];
                next[2] += 3.0 * f5 * mdotr * dz - f3 * muj[2];
            });
        }

        double dmax = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double ai = alpha_[i];
            for (int c = 0; c < 3; ++c)
            {
                const auto idx = 3 * static_cast<std::size_t>(i) + c;
                next_mu_[idx] *= ai;
                const double delta = std::abs(next_mu_[idx] - last_mu_[idx]);
                if (!std::isfinite(delta))
                {
                    last_pol_iters_ = it + 1;
                    last_mu_.clear();
                    throw std::runtime_error("PimInducedDipole: nonfinite SCC update");
                }
                dmax = std::max(dmax, delta);
            }
        }
        last_mu_.swap(next_mu_);
        if (dmax < tol_)
        {
            ok = true;
            ++it;
            break;
        }
    }
    last_pol_iters_ = it;
    last_pol_converged_ = ok;
    if (!ok)
    {
        last_mu_.clear();
        throw std::runtime_error("PimInducedDipole: induced-dipole SCC did not converge");
    }
    publish();

    // E_pol = −½ Σ μ · E^perm  [eV]
    double e = 0.0;
    for (std::size_t i = 0; i < 3 * count; i += 3)
    {
        e -= 0.5 * (last_mu_[i] * e_perm_[i] + last_mu_[i + 1] * e_perm_[i + 1] + last_mu_[i + 2] * e_perm_[i + 2]);
    }
    e_pol_ = k * e;
    f.meta.get(kEnergy) += e_pol_;
    // Polarization is a pair term.
    f.meta.get(kEnergyPair) += e_pol_;

    if (!ctx.forces_requested && !ctx.stress_requested)
        return;

    // Hellmann–Feynman forces at fixed μ:
    //   F_i = q_i E_i^μ + (μ_i · ∇) E_i^{q+μ}
    // excluding permanent charge–charge (q_i E_i^q).
    //
    // Configurational virial (Newton-pair form over the same per-pair
    // forces): W = ½ Σ_{i≠j} r_ij ⊗ f_ij, accumulated in Voigt order xx yy zz
    // xy xz yz [eV] into frame.meta kStress — positive trace ⇔ compressive,
    // same convention as PairCoulCut/EAM. Barostats (NoseHooverNH, PR-NPT,
    // Berendsen, NPH) read this trace, so PIM under NPT barostats on the full
    // polarization pressure.
    double v_xx = 0;
    double v_yy = 0;
    double v_zz = 0;
    double v_xy = 0;
    double v_xz = 0;
    double v_yz = 0;
#pragma omp parallel for schedule(static) reduction(+ : v_xx, v_yy, v_zz, v_xy, v_xz, v_yz)
    for (int i = 0; i < n; ++i)
    {
        const double qi = charge[i];
        const double* mui = last_mu_.data() + 3 * std::ptrdiff_t{i};
        double fix = 0;
        double fiy = 0;
        double fiz = 0;

        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            if ((alpha_[i] == 0 && alpha_[j] == 0) || outside(r2))
                return;
            const double qj = charge[j];
            const double* muj = last_mu_.data() + 3 * std::ptrdiff_t{j};
            const double r = std::sqrt(r2);
            const auto d = pim_damping(r, a3 * inv_root_[i] * inv_root_[j], tt_b);
            const double u = mui[0] * dx + mui[1] * dy + mui[2] * dz;
            const double v = muj[0] * dx + muj[1] * dy + muj[2] * dz;
            const double dot = mui[0] * muj[0] + mui[1] * muj[1] + mui[2] * muj[2];
            const auto [radial, ci, cj] = potentials::internal::pim_force_coefficients(d, r, r2, qi, qj, u, v, dot);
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
        });

        // Convert Gaussian force (e²/Å²) → eV/Å
        if (ctx.forces_requested)
        {
            fx[i] += k * fix;
            fy[i] += k * fiy;
            fz[i] += k * fiz;
        }
    }

    // Convert Gaussian virial (e²/Å) → eV, publish to the shared stress meta.
    if (ctx.stress_requested)
    {
        f.meta.get(kStress)[0] += k * v_xx;
        f.meta.get(kStress)[1] += k * v_yy;
        f.meta.get(kStress)[2] += k * v_zz;
        f.meta.get(kStress)[3] += k * v_xy;
        f.meta.get(kStress)[4] += k * v_xz;
        f.meta.get(kStress)[5] += k * v_yz;
    }
}

} // namespace ATV::cpu
