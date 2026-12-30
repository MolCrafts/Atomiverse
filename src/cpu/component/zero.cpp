/// @file cpu/component/zero.cpp
/// @brief Phase-agnostic accumulator-zeroing component implementations.

#include "atomiverse/cpu/component/zero.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include <algorithm>

namespace ATV::cpu
{

namespace
{
// Only the pair level contributes point energies and torques. Keep its
// last evaluation in the Frame while the other levels update their forces.
bool evaluates_pairs(const LaunchContext& ctx)
{
    const auto& md = ctx.runtime.md;
    return md.respa_level < 0 || md.respa_level == md.respa->level(ATV::md::RespaTerm::pair);
}
} // namespace

// ── ZeroForces ───────────────────────────────────────────────────

void ZeroForces::launch(const cpu::LaunchContext& ctx)
{
    if (!ctx.forces_requested)
        return;
    auto& f = ctx.frame;
    // Zero only the OWNED rows [0, n_local). In multi-rank the backing store
    // is sized to the loaded (global) atom count, so zeroing [0, atoms.size())
    // would touch ~global-N slots on every rank every step — measured as the
    // single largest scaling cost at high rank counts (it dwarfed the LJ
    // kernel). Ghost rows [n_local, n_local + n_ghost) are zeroed by
    // `CommBrick` right after it (re)populates them this step,
    // giving `CommBrick` its known-zero ghost baseline.
    // Single-rank: `owned_count` == atoms.size() and n_ghost == 0, so this is
    // the full (and only) array. See owned_range.h for the row-range contract.
    const int n = owned_count(ctx);
    if (evaluates_pairs(ctx))
    {
        for (auto key : kPointTorques)
        {
            if (f.has("atoms", key.key))
                std::fill_n(f.span(key).data(), n, 0.);
        }
    }
    // Hoisted once before the OMP region -- never span() inside a parallel
    // region (data race + the runtime resolution-budget assertion).
    AccReal* __restrict sp_fx = f.span(kAtom_fx);
    AccReal* __restrict sp_fy = f.span(kAtom_fy);
    AccReal* __restrict sp_fz = f.span(kAtom_fz);
    // On the team, split as every owner-row loop splits it (the integrator,
    // the chunk-force flush): each thread clears the rows it last wrote and
    // writes next. One thread clearing them all pulled every force row into
    // its cache, then each thread pulled its rows back (13 us per sweep of
    // 5196 rows on 24 EPYC 9755 cores). A tiny frame stays on the calling
    // thread.
    constexpr int kRowsPerThread = 1024;
    [[maybe_unused]] const int team = device::team_for(n, kRowsPerThread);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i)
    {
        sp_fx[i] = 0;
        sp_fy[i] = 0;
        sp_fz[i] = 0;
    }
}

// ── ZeroEnergy ───────────────────────────────────────────────────

void ZeroEnergy::launch(const cpu::LaunchContext& ctx)
{
    // Each evaluator accumulates into both `energy` and its term-specific field, so all of them are
    // cleared together. A `Bias` component adds to `energy` only, so `energy` can differ from the sum
    // of the terms.
    for (const auto* key : kEnergyAccumulators)
        ctx.frame.meta.get(*key) = 0;
    if (!evaluates_pairs(ctx))
        return;
    for (auto key : kPointEnergies)
    {
        if (ctx.frame.meta.contains(key.key))
            ctx.frame.meta.get(key) = 0;
    }
}

// ── ZeroStress ───────────────────────────────────────────────────

void ZeroStress::launch(const cpu::LaunchContext& ctx)
{
    if (!ctx.stress_requested)
        return;
    auto& f = ctx.frame;
    for (int k = 0; k < 6; ++k)
        f.meta.get(kStress)[k] = 0;
    // `stress_kinetic` is overwritten (not accumulated) by MD's
    // `KineticEnergy` at end_of_step, so it does not strictly need zeroing
    // -- but a driver without one (Evaluate, Minimize) must not export a
    // stale value carried in by the input frame.
    for (int k = 0; k < 6; ++k)
        f.meta.get(kStressKinetic)[k] = 0;
}

// ── ZeroKinetic ──────────────────────────────────────────────────

void ZeroKinetic::launch(const cpu::LaunchContext& ctx) { ctx.frame.meta.get(kKinetic) = 0; }

} // namespace ATV::cpu
