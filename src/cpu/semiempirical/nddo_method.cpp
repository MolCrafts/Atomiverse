/// @file src/cpu/semiempirical/nddo_method.cpp
/// @brief NDDO Driver loop: diagonalize → density → fock → check.

#include "atomiverse/cpu/semiempirical/nddo_method.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"
#include "atomiverse/cpu/semiempirical/stages/nddo_stages.h"
#include "result_units.h"

namespace ATV::cpu::semiempirical
{

namespace
{

/// @brief What a caller needs to judge a failed SCF: method, iterations,
///        final residuals and the thresholds they were judged against.
std::string nonconvergence_message(const NDDOSolver& solver, int iterations, double density_residual,
                                   double energy_residual)
{
    char buffer[480];
    std::snprintf(buffer, sizeof buffer,
                  "%s SCF did not converge in %d iteration(s): last "
                  "max|dP| = %.3e (density_tol %.3e), last |dE| = %.3e eV "
                  "(energy_tol %.3e eV), max|FP-PF| = %.3e eV. Both "
                  "tolerances must be met. Check the geometry, charge and "
                  "multiplicity, or raise max_iter.",
                  ATV::semiempirical::nddo_method_name(solver.method()), iterations, density_residual,
                  solver.density_tol(), energy_residual, solver.energy_tol(), solver.commutator_residual());
    return buffer;
}

} // namespace

struct NddoMethod::Workspace
{
    ConvergenceMetrics* metrics = nullptr;
    NDDOSolver* active_solver = nullptr;
    const LaunchContext* mounted = nullptr;
    int budget = -1;
    double density_residual = std::numeric_limits<double>::infinity();
    double energy_residual = std::numeric_limits<double>::infinity();
    std::array<NddoStep, 4> stages;
    NddoConverged criterion;

    explicit Workspace(NddoMethod& owner)
        : stages{{{ATV::nddo::Phase::diagonalize, "nddo_diagonalize", [this] { solver().scf_diagonalize(); }},
                  {ATV::nddo::Phase::density, "nddo_density", [this] { solver().scf_density(); }},
                  {ATV::nddo::Phase::fock, "nddo_fock", [this] { solver().scf_fock(); }},
                  {ATV::nddo::Phase::check, "nddo_check",
                   [this] {
                       solver().scf_check();
                       density_residual = solver().density_residual();
                       energy_residual = solver().energy_residual();
                       metrics->energy = solver().result().total_energy_ev;
                       metrics->residual = density_residual;
                       metrics->energy_change = energy_residual;
                   }}}},
          criterion(density_residual, energy_residual, 1.0, 1.0)
    {
        for (int i = 0; i < 4; ++i)
            owner.on(static_cast<ATV::nddo::Phase>(i)).add_ref(stages[i]);
        owner.add_criterion_ref(criterion);
    }

    [[nodiscard]] NDDOSolver& solver() const
    {
        if (!active_solver)
            throw std::logic_error("NddoMethod: stage outside an active solve");
        return *active_solver;
    }
};

NddoMethod::NddoMethod(ATV::semiempirical::SemiEmpiricalMethod method, int charge, int multiplicity)
    : NddoMethod(NddoControls(method, charge, multiplicity))
{
}

NddoMethod::NddoMethod(const NddoControls& controls)
    : NddoControls(controls), workspace_(std::make_unique<Workspace>(*this))
{
    cpu::Driver<ATV::nddo::Phase>::build();
}

// NOLINTNEXTLINE(bugprone-unsafe-to-allow-exceptions): a method that is solving refuses the move
NddoMethod::NddoMethod(NddoMethod&& other) noexcept(false)
    : cpu::Driver<ATV::nddo::Phase>([&]() -> cpu::Driver<ATV::nddo::Phase>&& {
          if (other.workspace_ && other.workspace_->active_solver)
              throw std::logic_error("cannot move an active NDDO solve");
          return static_cast<cpu::Driver<ATV::nddo::Phase>&&>(other);
      }()),
      NddoControls(other), iterations_(other.iterations_), energy_(other.energy_),
      heat_of_formation_(other.heat_of_formation_), energy_scale_(other.energy_scale_),
      charges_(std::move(other.charges_)), engine_(std::move(other.engine_)), workspace_(std::move(other.workspace_))
{
}

void NddoMethod::rebuild_(const cpu::Frame& reference, bool sto6g)
{
    if (!workspace_)
        throw std::logic_error("NddoMethod: cannot build a moved-from method");
    discard_evaluation();
    invalidate_result();
    engine_ = std::make_unique<NDDOSolver>(method(), charge(), multiplicity(), sto6g);
    if (units::needs_conversion(reference, "electronic"))
    {
        engine_->build(units::convert(reference, "electronic"), workspace_->mounted);
    }
    else
    {
        engine_->build(reference, workspace_->mounted);
    }
}

void NddoMethod::invalidate_result()
{
    clear_results_();
    iterations_ = 0;
    if (workspace_)
        workspace_->density_residual = std::numeric_limits<double>::infinity();
    if (engine_)
        engine_->invalidate_result();
}

void NddoMethod::clear_results_()
{
    this->mutable_outer_status().reset();
    energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    charges_.clear();
}

double NddoMethod::last_scc_residual() const
{
    return workspace_ ? workspace_->density_residual : std::numeric_limits<double>::infinity();
}

void NddoMethod::register_standalone_neighbors(cpu::Evaluate& pass, cpu::Frame& frame)
{
    invalidate_result();
    NddoNeighbors::register_single_point(pass, frame);
}

void NddoMethod::build_on(cpu::Runtime& rt)
{
    cpu::Driver<ATV::nddo::Phase>::build_on(rt);
    host_runtime_ = &rt;
}

void NddoMethod::destroy_on(cpu::Runtime& rt)
{
    if (attached_runtime_ != &rt)
        throw std::logic_error("NddoMethod: not attached to this Runtime");
    host_runtime_ = nullptr;
    cpu::Driver<ATV::nddo::Phase>::destroy_on(rt);
}

BigInt NddoMethod::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    publish_in_context_({ctx, frame, 0, 0, ctx.exec.forces_requested, ctx.exec.stress_requested},
                        /*accumulate=*/true, ATV::detail::iteration_cap(budget));
    return iterations_;
}

void NddoMethod::publish_in_context_(const cpu::LaunchContext& ctx, bool accumulate, int budget)
{
    if (!workspace_)
        throw std::logic_error("NddoMethod: cannot solve with a moved-from method");
    cpu::Runtime* const host = ctx.runtime.exec.runtime;
    if (host_runtime_ && host_runtime_ != host)
        throw std::logic_error("NddoMethod: already nested on another Runtime");
    auto& frame = ctx.frame;
    const ATV::detail::ScopeExit restore([this, runtime = host_runtime_, nested = nested_active_,
                                          accept_history = accept_history_, old_budget = workspace_->budget,
                                          mounted = workspace_->mounted] {
        host_runtime_ = runtime;
        nested_active_ = nested;
        accept_history_ = accept_history;
        workspace_->budget = old_budget;
        workspace_->mounted = mounted;
    });
    // Only a nested driver shares the parent's atoms. A QmEvaluator
    // borrows its runtime but needs a list of the private QM frame.
    workspace_->mounted = accumulate ? &ctx : nullptr;
    workspace_->budget = budget;
    host_runtime_ = host;
    nested_active_ = host != nullptr;
    // Line-search trials stage like committed solves (the step commits the
    // last one staged); MC trials and force preparation accept nothing.
    accept_history_ = !(ctx.runtime.exec.initializing_forces ||
                        (ctx.runtime.exec.trial_evaluation && !ctx.runtime.opt.line_search_trial));
    // The first call also builds the reference Hamiltonian. Use the
    // unwrapped molecule for that build as well as for the SCF.
    const cpu::internal::OpenPositions open(frame);
    publish(frame, ctx.forces_requested && ctx.runtime.exec.forces_requested, accumulate);
}

void NddoMethod::invalidate_inputs(InputChange changes, cpu::Runtime& runtime)
{
    reset_history();
    cpu::Driver<ATV::nddo::Phase>::invalidate_inputs(changes, runtime);
}

NddoMethod::~NddoMethod()
{
    // The plan contains references into workspace_: release every lifecycle
    // while those objects are still alive, as in the persistent DFTB2 driver.
    try
    {
        if (attached_runtime_)
        {
            NddoMethod::destroy_on(*attached_runtime_);
        }
        else
        {
            NddoMethod::shutdown();
        }
    }
    catch (...) // NOLINT(bugprone-empty-catch): the Runtime released every component before it threw
    {
    }
}

ATV::semiempirical::NDDOResult& NddoMethod::drive_(NDDOSolver& solver, const cpu::Frame& frame)
{
    if (!workspace_)
        throw std::logic_error("NddoMethod: cannot solve with a moved-from method");
    auto& work = *workspace_;
    if (work.active_solver)
        throw std::logic_error("NddoMethod: a solve is already active");
    if (attached_runtime_ && !nested_active_)
        throw std::logic_error("NddoMethod: a mounted method runs through its parent");
    this->metrics_ = ConvergenceMetrics{};
    work.metrics = &this->metrics_;
    work.active_solver = &solver;
    const ATV::detail::ScopeExit release_solver([&work] {
        work.metrics = nullptr;
        work.active_solver = nullptr;
    });
    iterations_ = 0;
    work.density_residual = std::numeric_limits<double>::infinity();
    work.energy_residual = std::numeric_limits<double>::infinity();
    work.criterion.set_tolerances(solver.density_tol(), solver.energy_tol());
    const int max_iter = work.budget < 0 ? solver.max_iter() : std::min(solver.max_iter(), work.budget);
    if (max_iter == 0)
    {
        solver.result().iterations = 0;
        throw std::runtime_error("NDDOSolver: zero SCF iteration budget");
    }
    solver.scf_prepare(frame, work.mounted);

    // A mounted method keeps its plan on the parent's Runtime. QmEvaluator borrows
    // a Runtime for one evaluation; standalone entry owns only this pass.
    cpu::Runtime* host = nested_active_ ? host_runtime_ : nullptr;
    cpu::Frame loop_frame;
    bool standalone = false;
    bool temporary_plan = false;
    auto release = [&] {
        if (temporary_plan)
        {
            temporary_plan = false;
            host->destroy_plan(this->plan());
        }
        if (standalone)
        {
            standalone = false;
            this->teardown_pass();
        }
    };
    try
    {
        if (!host)
        {
            if (!this->backend_)
                this->set_serial_on_replica();
            setup_pass(loop_frame);
            standalone = true;
            host = this->backend_.get();
        }
        else if (host != attached_runtime_)
        {
            host->build_plan(this->plan());
            temporary_plan = true;
        }
        iterations_ =
            static_cast<int>(cpu::Driver<ATV::nddo::Phase>::run_nested(host->context(), host->frame(), max_iter));
        release();
        solver.result().converged = this->converged();
        if (!solver.result().converged)
        {
            throw std::runtime_error(
                nonconvergence_message(solver, iterations_, work.density_residual, work.energy_residual));
        }
        const auto& result = solver.result();
        energy_ = result.total_energy_ev;
        heat_of_formation_ =
            units::convert(result.heat_of_formation_kcal_mol, units::PhysicalUnits::from_style("real").energy(),
                           units::PhysicalUnits::from_style("electronic").energy());
        charges_ = result.mulliken_charges;
        energy_scale_ = internal::energy_per_ev(frame);
        return solver.result();
    }
    catch (...)
    {
        try
        {
            release();
        }
        catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
        {
        }
        throw;
    }
}

void NddoMethod::publish_(NDDOSolver& solver, cpu::Frame& frame, bool forces_requested, bool accumulate)
try
{
    // Unit conversion and geometry validation can fail before the SCF starts.
    invalidate_result();
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (attached_runtime_)
                binding.emplace(*attached_runtime_, native);
            publish_native_(solver, native, forces_requested, accumulate);
        });
        energy_scale_ = internal::energy_per_ev(frame);
    }
    else
    {
        publish_native_(solver, frame, forces_requested, accumulate);
    }
    // Accept only after the complete requested evaluation has succeeded.
    // Forces use the current SCF state, independently of the accepted guess.
    if (accept_history_)
    {
        auto* transaction = host_runtime_ ? host_runtime_->context().exec.evaluation_transaction : nullptr;
        if (transaction && transaction->active())
        {
            transaction->enlist(*this);
            pending_solver_ = &solver;
            solver.stage_density();
        }
        else
        {
            solver.commit_density();
        }
    }
}
catch (...)
{
    clear_results_();
    // A failed SCF retains its own iteration count, trial energy and charges.
    if (solver.result().converged)
        solver.invalidate_result();
    throw;
}

void NddoMethod::publish_native_(NDDOSolver& solver, cpu::Frame& frame, bool forces_requested, bool accumulate)
{
    // NDDO has no lattice sums.
    const cpu::internal::OpenPositions open(frame);
    auto& result = drive_(solver, frame);
    if (forces_requested)
        solver.compute_forces(frame);
    solver.compute_orbitals();
    if (accumulate)
    {
        frame.meta.get(kEnergy) += result.total_energy_ev;
        frame.meta.get(kEnergyElectronic) += result.total_energy_ev;
    }
    else
    {
        frame.meta.get(kEnergy) = result.total_energy_ev;
        frame.meta.get(kEnergyElectronic) = result.total_energy_ev;
    }
    const int n = frame.nlocal();
    StorageReal* __restrict sp_charge = frame.span(kAtom_charge);
    for (int i = 0; i < n; ++i)
    {
        sp_charge[i] = static_cast<StorageReal>(result.mulliken_charges[static_cast<std::size_t>(i)]);
    }
    if (forces_requested)
    {
        const auto& fr = result;
        AccReal* __restrict fx = frame.span(kAtom_fx);
        AccReal* __restrict fy = frame.span(kAtom_fy);
        AccReal* __restrict fz = frame.span(kAtom_fz);
        for (int i = 0; i < n; ++i)
        {
            const auto base = 3 * static_cast<std::size_t>(i);
            const auto fxi = static_cast<AccReal>(fr.forces_ev_a[base + 0]);
            const auto fyi = static_cast<AccReal>(fr.forces_ev_a[base + 1]);
            const auto fzi = static_cast<AccReal>(fr.forces_ev_a[base + 2]);
            if (accumulate)
            {
                fx[i] += fxi;
                fy[i] += fyi;
                fz[i] += fzi;
            }
            else
            {
                fx[i] = fxi;
                fy[i] = fyi;
                fz[i] = fzi;
            }
        }
    }
}

void NddoMethod::commit_evaluation() noexcept
{
    if (pending_solver_)
        pending_solver_->commit_staged_density();
    pending_solver_ = nullptr;
}

void NddoMethod::discard_evaluation() noexcept
{
    if (pending_solver_)
        pending_solver_->discard_staged_density();
    pending_solver_ = nullptr;
}

} // namespace ATV::cpu::semiempirical
