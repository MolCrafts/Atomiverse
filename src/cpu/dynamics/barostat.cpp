/// @file cpu/dynamics/barostat.cpp
/// @brief CPU Berendsen isotropic barostat.

#include "atomiverse/cpu/dynamics/barostat.h"

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#include <stdexcept>
#endif

namespace ATV::cpu::md
{

Barostat::Barostat(double P_target, double tau_P, double dt, double bulk_modulus)
    : P_target_(P_target), tau_P_(tau_P), dt_(dt), bulk_modulus_(bulk_modulus)
{
    if (!(tau_P > 0.0) || !std::isfinite(tau_P))
        throw std::invalid_argument("Barostat: tau_P must be finite and > 0");
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::invalid_argument("Barostat: dt must be finite and > 0");
    set_P_target(P_target);
    set_bulk_modulus(bulk_modulus);
}

void Barostat::set_P_target(double P_target)
{
    if (!std::isfinite(P_target))
        throw std::invalid_argument("Barostat: P_target must be finite");
    P_target_ = P_target;
}

void Barostat::set_bulk_modulus(double bulk_modulus)
{
    if (!(bulk_modulus > 0.0) || !std::isfinite(bulk_modulus))
        throw std::invalid_argument("Barostat: bulk_modulus must be finite and > 0");
    bulk_modulus_ = bulk_modulus;
}

void Barostat::launch(const cpu::LaunchContext& ctx)
{
    if (!enabled_)
        return;
    auto& f = ctx.frame;

    // Volume from box (orthorhombic). For multi-rank the box is
    // identical across ranks, so V is the global volume.
    const double V = f.box.volume();
    if (V <= 0.0)
        return;

    // Scalar pressure P = +trace(σ)/(3V), positive ⇔ compressive:
    //   P = (2·KE + Σ virial) / (3·V).
    // `frame.meta.get(kStress)` holds the pair-virial part Σ r·F; the kinetic
    // part Σ m·v² (trace = 2·KE) lives in `frame.meta.get(kStressKinetic)`.
    // Berendsen runs at `end_of_step` @ -45, after `KineticEnergy` (@ -100)
    // wrote the kinetic part from the step's final velocities (the pressure is
    // evaluated at the end of the step). This `+trace/(3V)` convention is
    // identical to `NoseHooverNH`. In the run's pressure unit (× nktv2p), like
    // P_target and the bulk modulus (in pressure units).
    const double P = ATV::md::isotropic_pressure(f.meta.get(kStress).data(), f.meta.get(kStressKinetic).data(), V) *
                     ctx.runtime.units.pressure.scale();
    const double mu = ATV::md::berendsen_dilation(P, P_target_, dt_, tau_P_, bulk_modulus_);

    // Scale box edges. Single-rank or multi-rank: deterministic, identical
    // computation on every rank (P, V, μ are all global) so the box stays
    // consistent across ranks without any explicit broadcast.
    f.box.scale_isotropic(mu);

    // Affine-rescale owned atom positions.
    const int n = owned_count(ctx);
    // Hoisted once for both the owned and ghost rescale loops below.
    StorageReal* __restrict sp_x = f.span(kAtom_x);
    StorageReal* __restrict sp_y = f.span(kAtom_y);
    StorageReal* __restrict sp_z = f.span(kAtom_z);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        sp_x[i] *= mu;
        sp_y[i] *= mu;
        sp_z[i] *= mu;
    }

    // Ghost rows must also track the box transform. The next
    // CommBrick is skin-gated and may skip the refresh; if
    // ghosts retain their pre-scale absolute positions while the box
    // (and owner positions) have moved to the new scale, force
    // evaluators see owner→ghost separations corrupted by `(μ-1)*pos`. So
    // cached ghosts get the same dilation as owned atoms.
    const int n_total = force_count(ctx);
    if (n_total > n)
    {
#pragma omp parallel for schedule(static)
        for (int i = n; i < n_total; ++i)
        {
            sp_x[i] *= mu;
            sp_y[i] *= mu;
            sp_z[i] *= mu;
        }
    }

    // Keep this rank's slab bounds in lockstep with the rescaled box —
    // same as NoseHooverNH. Migration classifies owners against
    // `sublo/subhi` (absolute) while `dest_rank_for` uses box-length
    // fractions, and the subdomain-local cell grid derives its extents
    // from these bounds; letting them go stale degrades both as the box
    // breathes.
    if (cpu::multi_rank_dd(ctx.runtime))
    {
        ctx.runtime.md.dd->compute_sublo_subhi(f.box);
    }
}

} // namespace ATV::cpu::md
