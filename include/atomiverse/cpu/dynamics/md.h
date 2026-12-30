/// @file cpu/dynamics/md.h
/// @brief cpu::md::MD — the classical time-advance preset. Its termination is the
///        step budget: it runs every step it was asked for, unless a criterion stops it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "atomiverse/core/respa.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/reduce.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/component/path_coupling.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/adaptive_timestep.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nvt.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/record/profile_report.h"

namespace ATV::cpu::md
{

/// @brief CPU MD simulation driver.
///
/// Adds the always-on components in the constructor and, in `install_defaults()` at `build()`
/// time, those that the declared component requirements need:
///
///   - The kinetic stress `kStressKinetic` is written with the kinetic
///     energy by the always-on `KineticEnergy` (end_of_step), from the
///     velocities of the state the step leaves.
///   - Halo / exchange live on `ctx.md.comm` (`CommBrick`); the Plan
///     does not mount `CommBrick` / `Comm::exchange` / `CommBrick::forward_comm`.
/// A `NeighborConsumer` (pair evaluator, real-space Coulomb) without a `set_neighbor()` makes
/// `build()` throw, naming the component.
///
/// The shared setters (set_evaluator, set_neighbor, set_observer, set_record, set_thermo) come
/// from Driver; MD adds set_integrator, set_thermostat and set_barostat. A run ends with its step
/// budget. A criterion may stop it earlier: `sim.add_criterion(cpu::StopOnNaN{})`.
///
/// `on(phase).add()` binds any other component; the phase is always explicit.
///
/// Phase skeleton: after `initial_integrate`, `nflag = neighbor->decide()`;
/// `nflag==0` → `comm->forward_comm()`; else `comm->exchange()` +
/// `comm->borders()` + `neighbor->build()`; after force, `comm->reverse_comm()`
/// (newton). Halo/Migrate/NeighborList are Verlet engine ops, not independent
/// Plan cadences.
///
/// Usage:
/// @code{.cpp}
/// cpu::md::MD sim;
/// sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.8});
/// sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
/// sim.set_integrator(cpu::md::VelocityVerlet{0.001});
/// sim.set_thermo(100);
/// sim.build();
/// sim.run(frame, 1000);
/// @endcode
class MD : public Driver<ATV::md::Phase>
{
  public:
    /// @brief Flush the deferred component `destroy()` of a live continuable run.
    ~MD() override { this->flush_live_(); }
    MD(const MD&) = delete;
    MD& operator=(const MD&) = delete;
    MD(MD&&) = delete;
    MD& operator=(MD&&) = delete;

    /// @brief Advance the system for `n_steps` MD steps.
    ///
    /// **Continuable.** Consecutive calls extend one trajectory — the standard
    /// `run(burn_in); run(sample); …` pattern. @see Driver::begin_run_
    ///
    /// @param frame Host-resident system state, updated in place.
    /// @param n_steps Step budget.
    /// @return Number of iterations actually executed (may be below the
    ///         budget when a user criterion stops the loop).
    BigInt run(cpu::Frame& frame, BigInt n_steps)
    {
        if (n_steps < 0)
            throw std::invalid_argument("MD step budget must be nonnegative");
        setup_only_ = n_steps == 0;
        this->begin_run_(frame);
        // The state a later run continues from is always part of the result,
        // also where the caller's Frame had no such column (`Column::unset`).
        for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
            (void)frame.span(key);
        for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
            (void)frame.span(key);
        (void)frame.span(kAtom_image);
        (void)frame.span(kAtom_tag);
        // History advances per operation, even for repeated bindings of one bias.
        std::unordered_map<cpu::Bias*, BigInt> bindings;
        for (const auto& slot : this->plan().slots)
        {
            for (const auto& op : slot.ops)
            {
                if (auto* bias = dynamic_cast<cpu::Bias*>(op.component))
                    ++bindings[bias];
            }
        }
        for (auto [bias, count] : bindings)
        {
            if (n_steps > std::numeric_limits<BigInt>::max() / count)
                throw std::overflow_error("MD bias launch budget overflow");
            bias->reserve_history(n_steps * count);
        }
        this->backend_->prepare_run(this->step_counter_);
        if (adaptive_timestep())
        {
            Runtime::DispatchScope dispatch(this->backend_.get());
            prepare_adaptive_step_(frame);
        }
        // Every run writes the current state first (recorders on cadence, never
        // a step twice), so a recorder's frame `s` is the state after `s`
        // steps.
        this->backend_->setup_output(this->step_counter_);
        BigInt iterations = 0;
        for (BigInt s = 0; s < n_steps; ++s)
        {
            this->mutable_outer_status().reset();
            // Flag the final step so cadence-gated end-of-step collectives
            // (mpi::Reduce under set_scalar_reduce_every > 1) always publish
            // globally-reduced scalars before run() returns.
            this->backend_->context().md.is_last_step = (s == n_steps - 1);
            this->step_once(this->next_step_());
            ++iterations;
            if (this->poll_criteria_(s) != Verdict::Continue)
                break;
        }
        this->backend_->context().md.is_last_step = false;
        // Every asynchronous capture of this run is consumed before `run()`
        // returns (continuation defers teardown, so the barrier is explicit);
        // a consumer failure fails the run here.
        this->backend_->drain_capture();
        // Built-in end-of-run report (time + memory). Collective + rank-0
        // render; always emitted.
        this->emit_run_summary("md");
        this->backend_->checkpoint_inputs();
        return iterations;
    }

    MD()
    {
        // Force/energy accumulators every force eval. Stress zeroing is
        // opt-in in install_defaults() (NVT does not need a stress tensor),
        // and Verlet nflag skips exchange on forward_comm steps.
        this->on(ATV::md::Phase::pre_force).add(ZeroForces{}, -1000).add(ZeroEnergy{}, -999);
        this->on(ATV::md::Phase::end_of_step).add(ZeroKinetic{}, -1000).add(KineticEnergy{}, -100);
    }

    // ─── MD-specific categorical setters ────────────────────────────
    //
    // set_evaluator, set_neighbor, set_observer, set_record, set_thermo
    // are inherited from Driver.

    /// @brief Choose the next Verlet interval at setup and after every N completed steps.
    /// @param xmax Positive displacement limit [run length].
    /// @param every Positive number of steps between production estimates.
    /// @param tmin Optional lower bound [run time], nonnegative.
    /// @param tmax Optional positive upper bound [run time], above tmin.
    /// @param emax Optional positive work estimate limit [run energy].
    /// @param group_mask Positive bits selecting atoms.group_mask, or all integrated rows.
    void set_adaptive_timestep(double xmax, int every = 1, std::optional<double> tmin = {},
                               std::optional<double> tmax = {}, std::optional<double> emax = {},
                               std::optional<int> group_mask = {});

    /// @brief Inspect the active interval limits.
    /// @return Borrowed selector until unfix("adaptive_timestep"), or nullptr for fixed steps.
    [[nodiscard]] const AdaptiveTimestep* adaptive_timestep() const;

    /// @brief Read the integrator clock.
    /// @return Upcoming interval [run time].
    [[nodiscard]] double timestep() const;

    /// @brief Read the completed trajectory time.
    /// @return Elapsed time [run time].
    [[nodiscard]] double time() const
    {
        if (!this->live_ || !this->backend_ || this->backend_->failed())
            return 0;
        return this->backend_->context().md.clock.time_at(this->step_counter_, timestep());
    }

    void build_on(cpu::Runtime& rt) override
    {
        if (adaptive_timestep())
            throw std::logic_error("Adaptive timesteps require a top-level MD run");
        Driver<ATV::md::Phase>::build_on(rt);
    }

    /// @brief Configure the time integrator.
    template <typename I>
        requires(!std::is_lvalue_reference_v<I>)
    void set_integrator(I&& integ)
    {
        this->set_singular_default_owned_(std::forward<I>(integ), integrator_set_, "set_integrator");
    }

    template <typename I>
    void set_integrator_ref(I& integ)
    {
        this->set_singular_default_ref_(integ, integrator_set_, "set_integrator_ref");
    }

    template <typename I>
    void set_integrator(I&) = delete;

    /// @brief Add a thermostat. Plural: each call appends; insertion order
    /// preserved.
    template <typename T>
        requires(!std::is_lvalue_reference_v<T>)
    void set_thermostat(T&& t)
    {
        this->bind_defaults(std::forward<T>(t));
    }

    template <typename T>
    void set_thermostat_ref(T& t)
    {
        this->bind_defaults_ref(t);
    }

    template <typename T>
    void set_thermostat(T&) = delete;

    /// @brief Add a barostat. Plural.
    template <typename Bs>
        requires(!std::is_lvalue_reference_v<Bs>)
    void set_barostat(Bs&& b)
    {
        this->bind_defaults(std::forward<Bs>(b));
    }

    template <typename Bs>
    void set_barostat(Bs&) = delete;

    /// @brief Configure a canonical (NVT) ensemble in one call: velocity-Verlet
    /// integration bundled with a selectable thermostat (Nose-Hoover or CSVR),
    /// instead of a separate `set_integrator` + `set_thermostat`.
    ///
    /// Expands the `NVT` config into the existing `VelocityVerlet` integrator
    /// plus the chosen thermostat, each registered with its own validated phase
    /// bindings (Nose-Hoover half-steps on initial/final integrate; CSVR rescale
    /// on end_of_step). Equivalent to the explicit two-call form.
    ///
    /// @param cfg NVT configuration (dt, T, tau, thermostat kind, seed, ramp).
    void set_nvt(const NVT& cfg)
    {
        this->set_integrator(VelocityVerlet{cfg.dt()});
        const auto bind = [&](auto thermostat) {
            if (const auto& ramp = cfg.ramp())
                thermostat.set_ramp(ramp->T_stop, ramp->first, ramp->last);
            this->bind_defaults(std::move(thermostat));
        };
        if (cfg.thermostat() == NVT::Thermostat::CSVR)
        {
            bind(FixCSVR{cfg.T(), cfg.tau(), cfg.dt(), cfg.seed()});
        }
        else
        {
            bind(NoseHoover{cfg.T(), cfg.tau(), cfg.dt()});
        }
    }

    /// @brief Integrate with the multiple-timestep rRESPA scheme instead of
    ///        velocity Verlet.
    ///
    /// The integrator's timestep is the outermost level's. Single rank only.
    /// Components that cannot take part are refused at the first run
    /// (`ATV::md::respa_op_levels`).
    /// @param schedule Levels, loop counts and term levels; checked here.
    void set_respa(ATV::md::Respa schedule)
    {
        if (this->live_)
            throw std::logic_error("run_style respa must be chosen before the first run()");
        schedule.check();
        respa_.emplace(std::move(schedule));
    }
    /// @brief Inspect this driver’s integration schedule.
    /// @return The rRESPA schedule, or null for velocity Verlet.
    const ATV::md::Respa* respa() const { return respa_ ? &*respa_ : nullptr; }

    /// @brief Set the cadence of the global scalar `MPI_Allreduce` (energy /
    /// kinetic / stress). Default 1 = every step. A value > 1 fires the reduce
    /// only at setup, after every Nth completed step and on the last step of
    /// a run — the steps a thermo / recorder of cadence N writes (completed
    /// step N, 2N, …) — eliding the per-step latency-bound collective. ONLY
    /// valid when no per-step consumer reads the reduced scalars (NVE /
    /// per-atom Langevin, where the global energy/stress are pure diagnostics
    /// sampled every N steps). MUST stay 1 whenever a NoseHoover thermostat or
    /// barostat is active — those integrate the global temperature/pressure
    /// every step. Set N to align with the thermo / recorder sampling stride so
    /// sampled steps see globally-reduced scalars.
    /// @param every Steps between reductions, >= 1.
    void set_scalar_reduce_every(int every)
    {
        if (every < 1)
            throw std::invalid_argument("MD: scalar_reduce_every must be >= 1");
        scalar_reduce_every_ = every;
    }

    /// @brief Take over the spatial `DomainDecomposition` that another MD released.
    ///
    /// Call BEFORE `build()`. The new MD then reuses the partition state (`n_local`,
    /// `tag_to_local`, `sublo/subhi`, `cuts`) of the previous stage, whose `release_dd()` returned it.
    /// Without this a new MD partitions from scratch (`first_partition = true`) and takes the ghost
    /// rows
    /// left in the frame for owned atoms.
    void adopt_dd(std::unique_ptr<cpu::md::mpi::DomainDecomposition> dd)
    {
        if (!this->backend_)
            this->backend_ = std::make_unique<BackendT>();
        this->backend_->adopt_dd(std::move(dd));
    }

    /// @brief Release the DD for the next stage to adopt.
    ///
    /// Call AFTER the last `run()` of this stage and BEFORE letting this
    /// MD destruct. Returns nullptr if no DD is owned.
    std::unique_ptr<cpu::md::mpi::DomainDecomposition> release_dd()
    {
        if (!this->backend_)
            return nullptr;
        return this->backend_->release_dd();
    }

    /// @brief Built-in end-of-run summary: the time breakdown (one row per
    /// profile category + Loop), the load balance, a per-component table
    /// (harmonic_bond / charmm_dihedral / pppm / …) so bonded terms are not
    /// opaque, and a memory breakdown. Emitted at the end of every `run()`
    /// while the profile records components (the CPU default);
    /// `enable_profiling(ProfileLevel::off)` silences it. Collective over the
    /// domain communicator; rendered on rank 0.
    void emit_run_summary(std::string_view stage) override
    {
        if (!this->backend_ || this->backend_->profile().level() < ProfileLevel::components)
            return;
        const cpu::Context& ctx = this->backend_->context();
        cpu::emit_profile_table(cpu::reduce_profile(this->backend_->profile(), ctx), stage);
        cpu::emit_memory_table(
            cpu::reduce_memory(this->backend_->collect_component_memory(), cpu::read_peak_rss_kb(), ctx), stage);
    }

  protected:
    void validate_components() const override
    {
        this->require_integrator();
        this->require_force();
    }

    void publish_schedule_(cpu::Context& context) override
    {
        if (respa_ && !driven_types_.empty())
            throw std::invalid_argument("FixMove: use ordinary VelocityVerlet without rRESPA");
        if (respa_ && context.mpi_size > 1)
            throw std::runtime_error("run_style respa runs on a single rank only");
        context.md.driven_types = driven_types_;
        context.md.clock = {};
        context.md.setup_only = setup_only_;
        context.md.respa = respa_ ? &*respa_ : nullptr;
    }

    void install_defaults() override
    {
        const auto s = this->scan_pending_infra_();

        // Global scalar reduction (single-rank no-op). Same on().add path
        // as any plugin; skip if a previous build already mounted one.
        if (!this->pending_named_("reduce"))
            this->bind_defaults(mpi::Reduce{scalar_reduce_every_});

        // Force styles accumulate the virial into `kStress` on every force phase, whether or not a
        // component reads it, and the Frame exports it (to_molpy, the XYZ comment, *.mrec meta). It is
        // therefore zeroed before each evaluation, or it would sum over all steps.
        if (!this->pending_named_("zero_stress"))
            this->on(ATV::md::Phase::pre_force).add(ZeroStress{}, -998);

        // Halo / exchange / reverse live on `ctx.md.comm` (Runtime Verlet
        // and linear wrap). Constraint and charge-updater ghost refresh is
        // owned by the plugin packer
        // (`ctx.md.comm->forward_comm(*this)` / `ChargePacker`).

        this->throw_if_missing_neighbor_list_(s, "MD", "Add `sim.set_neighbor(cpu::NeighborList<>{cutoff, skin})`.");
    }

  private:
    void compile_schedule_(const Plan<cpu::Component>& schedule) override;
    std::vector<int> driven_types_;
    void prepare_adaptive_step_(cpu::Frame& frame);
    std::optional<std::string> integrator_set_;
    int scalar_reduce_every_ = 1;
    bool setup_only_ = false;
    std::optional<ATV::md::Respa> respa_;
};

} // namespace ATV::cpu::md
