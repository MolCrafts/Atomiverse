/// @file cpu/path/path_driver.h
/// @brief cpu::PathDriver — the coupled-replica preset: N replicas, all must converge.
///
/// The replicas are held by `ReplicaSet` (`cpu/replica/replica_set.h`).
///
/// ## Termination
///
/// The driver publishes `ReplicaSet::converged_fraction()` onto
/// `ConvergenceMetrics::replicas_converged`, and the `cpu::AllReplicasConverged`
/// criterion this preset attaches applies the AND (converged at exactly 1.0). One
/// unconverged image keeps the whole chain running. A user can add criteria
/// (`neb.add_criterion(StopOnNaN{})`).
///
/// ## The loop
///
/// @code
///   expand one Frame -> N replicas (ReplicaExpansion)
///   repeat:
///     for each replica i:            <- force is PER-replica
///        point the runtime at replica i's Frame; run the `force` phase
///     run `couple`                   <- band-wide: sees all replicas via ctx.path
///     run `search_direction` .. `end_of_step`
///     stop when every replica reports converged
///   collapse N replicas -> the caller's one Frame
/// @endcode
///
/// ## One runtime for all replicas
///
/// A component cannot be cloned, so there is one runtime and one plan for the whole band, reached
/// through `ctx.path`. The `force` phase is replayed once per replica with the runtime's frame
/// re-pointed; the band-wide phases run once and see every replica. Per-replica convergence is kept
/// on `ReplicaSet`.
///
/// Force-phase components that cache per-frame state (a neighbor list) are invalidated by every
/// replica switch and rebuild N times per iteration.
#pragma once

#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/component/path_coupling.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu
{

class PathDriver : public Driver<ATV::path::Phase>
{
  public:
    bool requires_full_frame() const override { return true; }
    /// @brief The coupled-replica preset. Attaches `AllReplicasConverged` as its criterion.
    ///
    /// The criterion reads `ConvergenceMetrics::replicas_converged` (the converged fraction of the
    /// band)
    /// and stops the loop at 1.
    ///
    /// The driver zeroes the force accumulators at the head of the `force` phase (orders −1000 /
    /// −999, as
    /// in `md::MD`). The phase runs once per replica, so every image starts from zero;
    /// `NebCoupling` clears the frozen endpoints and fixed atom forces.
    PathDriver()
    {
        this->add_criterion(cpu::AllReplicasConverged{});
        this->on(ATV::path::Phase::force).add(cpu::ZeroForces{}, -1000).add(cpu::ZeroEnergy{}, -999);
    }

    /// @brief Advance the band until every replica converges, or `max_iter` runs out.
    ///
    /// @param frame Initial state. Expanded into the band on the way in; **overwritten**
    ///        with the collapsed result on the way out (for CI-NEB: the saddle-point
    ///        geometry). Frame in, Frame out — the facade currency is unchanged.
    /// @param expansion The strategy that generates the band. Borrowed for the call.
    /// @param max_iter Iteration budget for the whole chain.
    /// @return Iterations actually executed.
    BigInt run(cpu::Frame& frame, const ReplicaExpansion& expansion, BigInt max_iter)
    {
        ReplicaSet band(frame, expansion);

        // setup_pass binds the backend to replica 0's frame. Every replica has the same
        // atom count and topology (they are expansions of ONE frame), so components size
        // their buffers once and stay valid as the active frame is swapped underneath.
        if (!this->backend_)
            this->backend_ = std::make_unique<cpu::Runtime>();
        auto& ctx = this->backend_->context();
        // Band-wide components need the dimension while building workspaces.
        struct BandScope
        {
            explicit BandScope(cpu::PathServices& services) : path(services) {}
            BandScope(const BandScope&) = delete;
            BandScope& operator=(const BandScope&) = delete;
            ~BandScope() { path = {}; }
            cpu::PathServices& path;
        } scope{ctx.path};
        ctx.path.replicas = &band;
        setup_pass(band.frame(0));

        BigInt iters = 0;
        for (BigInt s = 0; s < max_iter; ++s)
        {
            mutable_outer_status().reset();

            // ── Per-replica: force ────────────────────────────────────────────
            for (int i = 0; i < band.size(); ++i)
            {
                ctx.path.active = i;
                this->backend_->set_frame(band.frame(i));
                this->backend_->run_stage(ATV::path::Phase::force, s);
            }
            ctx.path.active = -1;

            // ── Band-wide: couple → direction → line search → convergence → eos ──
            // These see every replica through ctx.path.replicas. The active frame is left pointing
            // at the
            // last replica, so a band-wide component must not read ctx.frame.
            for (const auto p :
                 {ATV::path::Phase::couple, ATV::path::Phase::search_direction, ATV::path::Phase::line_search,
                  ATV::path::Phase::convergence_check, ATV::path::Phase::end_of_step})
            {
                this->backend_->run_stage(p, s);
            }

            ++iters;

            // PUBLISH what the band measured; let the criterion DECIDE. The driver used
            // to write `converged = true` itself the moment every replica had settled —
            // the same "the algorithm judges itself" mistake LBFGS made, and the reason
            // the replica table had to exist in the first place.
            metrics().replicas_converged = band.converged_fraction();

            if (poll_criteria_(s) != Verdict::Continue)
                break;
        }

        band.collapse_into(frame, expansion);
        teardown_pass();
        return iters;
    }

  protected:
    /// A Path run needs something to compute forces on each replica and something to
    /// move them. The coupling component is NOT required here: an uncoupled band is
    /// just N independent minimizations, which is a legitimate (if pointless) thing to
    /// run, and refusing it would mean this driver knew what NEB is. Nested
    /// method-drivers count as HF force sources via cross-cast.
    void validate_components() const override
    {
        this->require_force();
        this->require_optimizer();
    }
};

} // namespace ATV::cpu
