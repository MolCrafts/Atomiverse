/// @file cuda/minimize/minimize.cu
/// @brief Submit predicated minimizer moves and retrieve the first terminal state.
#include "atomiverse/core/internal/cleanup.h"
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include <algorithm>
#include <tuple>
#include <utility>

namespace ATV::cuda::minimizer
{
namespace
{
using internal::State;

__global__ void decide(State* state, const Verdict* votes, const bool* required, std::size_t count,
                       const ForceFault* fault)
{
    if (!state->enabled)
        return;
    driver::internal::DeviceVerdict decision;
    decision.stopped = state->internal_invalid || state->search_exhausted || state->distance_failed;
    for (std::size_t i = 0; i < count; ++i)
        decision.add(i, votes[i], required[i]);
    if (fault && fault->kinds)
    {
        state->fault = *fault;
        decision.stopped = true;
    }
    ++state->completed;
    state->decision = decision;
    state->enabled = static_cast<int>(decision.result() == Verdict::Continue);
}

/// Steepest descent divides by the mass of every atom that may move.
void require_mobile_masses(cpu::Frame& frame, bool selected)
{
    const auto mass = std::as_const(frame).span(kAtom_mass);
    const int* fixed = selected ? frame.span(ATV::minimizer::kAtomFixed).data() : nullptr;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if ((!fixed || !fixed[i]) && (!std::isfinite(mass[i]) || mass[i] <= 0))
            throw std::invalid_argument("Set finite positive atoms.mass for every mobile atom");
    }
}

/// Whether the optimizer writes trace records on the device.
bool writes_trace(const Component& component)
{
    const auto& t = typeid(component);
    return t == typeid(CG) || t == typeid(LBFGS) || t == typeid(SteepestDescent);
}

/// Whether every launch of the component does nothing once the run has ended.
/// An unknown component may have host side effects or a kernel without a phase
/// predicate, so its exact launch count has to be preserved.
bool is_predicated(const Component& component)
{
    const auto& t = typeid(component);
    return t == typeid(ZeroForces) || t == typeid(ZeroEnergy) || t == typeid(ZeroStress) || t == typeid(BondHarmonic) ||
           t == typeid(PairLJCut) || t == typeid(NeighborList) || t == typeid(AngleHarmonic) ||
           t == typeid(DihedralFourier) || t == typeid(InternalCoordinates) || writes_trace(component) ||
           t == typeid(FIRE) || t == typeid(ProjectedGradient) || t == typeid(IsotropicCellRelax) ||
           t == typeid(AnisotropicCellRelax) || t == typeid(JointIsotropicRelax) ||
           dynamic_cast<const internal::PredicatedForce*>(&component) != nullptr ||
           dynamic_cast<const Criterion*>(&component) != nullptr ||
           dynamic_cast<const AsyncConsumer*>(&component) != nullptr;
}
} // namespace

internal::Batch::~Batch()
{
    cudaFree(device);
    cudaFree(block);
    cudaFreeHost(pinned);
    cudaFreeHost(enabled);
    cudaFree(votes);
    cudaFree(requirements);
}

void internal::Batch::prepare(bool retain_trace, cudaStream_t stream)
{
    ATV_CUDA_CHECK(device_malloc(&device, sizeof(State)));
    ATV_CUDA_CHECK(cudaMallocHost(&enabled, sizeof(int)));
    if (!retain_trace)
        return;
    ATV_CUDA_CHECK(device_malloc(&block, sizeof(TraceBlock)));
    ATV_CUDA_CHECK(cudaMallocHost(&pinned, sizeof(TraceBlock)));
    ATV_CUDA_CHECK(cudaMemsetAsync(block, 0, sizeof(TraceBlock), stream));
}

BigInt internal::Batch::next_chunk(BigInt remaining)
{
    if (!submissions.wait_below(single_step ? 1 : 2))
        return 0;
    return std::min(remaining, single_step ? BigInt{1} : TraceBlock::capacity);
}

void internal::Batch::publish(cudaStream_t stream)
{
    // The producer admits one chunk at a time. Until its callback is
    // queued, only older chunks can retire. Stream order protects both
    // pinned slots from reuse while the callback reads them.
    ATV_CUDA_CHECK(cudaMemcpyAsync(enabled, &device->enabled, sizeof(int), cudaMemcpyDeviceToHost, stream));
    if (block)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(pinned, block, sizeof(TraceBlock), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(&block->size, 0, sizeof(block->size), stream));
    }
    auto deliver = [](void* data) noexcept {
        auto& batch = *static_cast<Batch*>(data);
        if (batch.pinned && !batch.delivery_error)
        {
            try
            {
                if (batch.pinned->size < 0 || batch.pinned->size > TraceBlock::capacity)
                    throw std::logic_error("invalid minimizer trace size");
                auto* first = batch.pinned->records;
                batch.trace->insert(batch.trace->end(), first, first + batch.pinned->size);
            }
            catch (...)
            {
                batch.delivery_error = std::current_exception();
            }
        }
        batch.submissions.retire(!*batch.enabled || static_cast<bool>(batch.delivery_error));
    };
    submissions.add();
    try
    {
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchHostFunc(stream, deliver, this));
#else
        ATV_CUDA_CHECK(cudaLaunchHostFunc(stream, deliver, this));
#endif
    }
    catch (...)
    {
        submissions.retire(false);
        throw;
    }
}

std::vector<Criterion::DevicePolicy> Minimize::device_policies_(internal::CellRun* cell)
{
    std::vector<Criterion::DevicePolicy> policies;
    for (auto* criterion : criteria_)
    {
        auto* p = dynamic_cast<PressureConverged*>(criterion);
        auto* s = dynamic_cast<StressConverged*>(criterion);
        if (p || s)
        {
            if (!cell)
                throw std::invalid_argument("Cell criteria require a cell optimizer");
            const double unit = backend_->context().units.ev_per_cubic_angstrom();
            internal::CellRule rule =
                p ? internal::CellRule{p->target_, units::resolve_style_default(p->tolerance_, 1e-5 * unit)}
                  : internal::CellRule{s->target_,
                                       units::resolve_style_default(s->tolerance_, 1e-4 * unit),
                                       {s->axes_[0], s->axes_[1], s->axes_[2]}};
            policies.push_back(rule.bind(cell->device));
        }
        else
        {
            if (cell && dynamic_cast<StopOnNaN*>(criterion))
                cell->stop_on_nan = true;
            policies.push_back(criterion->device_policy());
            if (cell && !policies.back())
                throw std::invalid_argument("Cell relaxation requires device criteria");
        }
    }
    return policies;
}

ProjectedGradient* Minimize::projected_gradient_()
{
    ProjectedGradient* projected = nullptr;
    for (auto* component : this->plan_.components())
    {
        if (auto* p = dynamic_cast<ProjectedGradient*>(component))
            projected = p;
    }
    auto* distance = criteria_.size() == 1 ? dynamic_cast<DistanceConverged*>(criteria_.front()) : nullptr;
    if (projected)
    {
        if (!distance)
        {
            throw std::invalid_argument("Use DistanceConverged alone "
                                        "with CUDA ProjectedGradient");
        }
        for (const auto& slot : this->plan_.slots)
        {
            for (const auto& op : slot.ops)
            {
                if (op.component->changes_box(slot.phase))
                    throw std::invalid_argument("ProjectedGradient requires a fixed cell");
            }
        }
    }
    else if (distance)
    {
        throw std::invalid_argument("Use DistanceConverged with CUDA ProjectedGradient");
    }
    return projected;
}

void Minimize::arm_(internal::Batch& batch, bool retain_trace)
{
    auto& context = backend_->context();
    batch.prepare(retain_trace, static_cast<cudaStream_t>(context.stream));
    const State initial{};
    const auto count = criteria_.size();
    auto required = std::make_unique<bool[]>(count);
    for (std::size_t i = 0; i < count; ++i)
        required[i] = criteria_[i]->contributes_to_convergence();
    ATV_CUDA_CHECK(device_malloc(&batch.votes, count * sizeof(Verdict)));
    ATV_CUDA_CHECK(device_malloc(&batch.requirements, count * sizeof(bool)));
    ATV_CUDA_CHECK(cudaMemcpy(batch.device, &initial, sizeof(State), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(batch.requirements, required.get(), count * sizeof(bool), cudaMemcpyHostToDevice));
    context.opt.batch = &batch;
    context.opt.enabled = &batch.device->enabled;
}

std::pair<BigInt, bool> Minimize::run_resident_(internal::Batch& batch,
                                                const std::vector<Criterion::DevicePolicy>& policies, BigInt max_iter)
{
    auto& context = backend_->context();
    auto& opt = context.opt;
    auto* const stream = static_cast<cudaStream_t>(context.stream);
    DispatchGuard guard{*this};
    BigInt s = 0;
    while (s < max_iter)
    {
        // Ramp from one iteration to a full trace block. Early
        // convergence then leaves few predicated trials in flight.
        const auto count = batch.next_chunk(std::min(s + 1, max_iter - s));
        if (!count)
            break;
        const auto end = s + count;
        for (; s < end; ++s)
        {
            step_once(s);
            for (std::size_t i = 0; i < policies.size(); ++i)
                policies[i](&batch.device->metrics, s, opt.enabled, batch.votes + i, context.stream);
            decide<<<1, 1, 0, stream>>>(batch.device, batch.votes, batch.requirements, policies.size(),
                                        backend_->frame().force_fault);
        }
        batch.publish(stream);
        if (batch.single_step && status_.stop_requested)
            break;
    }

    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    State result{};
    ATV_CUDA_CHECK(cudaMemcpy(&result, batch.device, sizeof(State), cudaMemcpyDeviceToHost));
    if (batch.delivery_error)
        std::rethrow_exception(batch.delivery_error);
    if (result.failure)
        internal::throw_line_failure(result.failure, backend_->frame());
    if (!result.decision.invalid)
    {
        metrics_ = result.metrics;
        if (batch.check)
        {
            batch.check->last_energy_ = metrics_.energy;
            batch.check->max_force_ = metrics_.max_force;
        }
        if (result.fault.kinds)
            cuda::throw_if_force_fault(backend_->frame());
    }
    if (result.internal_invalid)
        throw std::runtime_error("Invalid internal geometry or unresolved Wilson gradient");
    if (result.search_exhausted)
        mutable_outer_status().reason = batch.exhausted_reason;
    if (status_.stop_requested)
    {
        result.decision.stopped = true;
        result.decision.reason = driver::internal::DeviceVerdict::none;
    }
    const bool stopped = publish_verdict_(result.decision) != Verdict::Continue;
    opt.enabled = nullptr;

    if (stopped && context.capture)
        context.capture->drain(true);
    return {result.completed, stopped};
}

BigInt Minimize::run(cpu::Frame& frame, BigInt max_iter)
{
    if (max_iter < 0)
        throw std::invalid_argument("Minimize iteration budget must be nonnegative");
    bool descent = false;
    internal::CellRun* cell = nullptr;
    for_each_pending_mut([&](Component& c) {
        descent |= dynamic_cast<SteepestDescent*>(&c) != nullptr;
        if (auto* iso = dynamic_cast<IsotropicCellRelax*>(&c))
            cell = &iso->run_;
        if (auto* aniso = dynamic_cast<AnisotropicCellRelax*>(&c))
            cell = &aniso->run_;
        if (auto* joint = dynamic_cast<JointIsotropicRelax*>(&c))
            cell = &joint->run_;
    });
    if (cell)
    {
        cpu::minimizer::internal::require_unconstrained_cell(frame);
        if (!(frame.box.volume() > 0) || !std::isfinite(frame.box.volume()))
            throw std::invalid_argument("Cell relaxation requires positive finite volume");
        cell->stop_on_nan = false;
    }
    const auto mobile = cpu::minimizer::internal::mobile_count(frame, false);
    if (descent)
        require_mobile_masses(frame, mobile.has_value());
    // Keep the immutable mask alive through graph destruction, including
    // partial teardown on failure. No mask storage for unselected runs.
    std::unique_ptr<int, decltype(&cudaFree)> mask(nullptr, cudaFree);
    internal::Batch batch;
    try
    {
        // Wilson incidence omits fixed columns when components build.
        if (!backend_)
            backend_ = std::make_unique<cuda::Backend>();
        auto& context = backend_->context();
        auto& opt = context.opt;
        if (mobile && *mobile != frame.nlocal())
        {
            const auto bytes = frame.nlocal() * sizeof(int);
            int* device = nullptr;
            ATV_CUDA_CHECK(device_malloc(&device, bytes));
            mask.reset(device);
            ATV_CUDA_CHECK(
                cudaMemcpy(device, frame.span(ATV::minimizer::kAtomFixed).data(), bytes, cudaMemcpyHostToDevice));
        }
        opt.fixed = mask.get();
        opt.mobile = mobile.value_or(frame.nlocal());
        setup_pass(frame);
        std::vector<Criterion::DevicePolicy> policies;
        bool resident = max_iter > 0;
        bool retain_trace = false;
        for_each_pending([&](const Component& component) {
            retain_trace |= writes_trace(component);
            resident &= is_predicated(component);
        });
        {
            DispatchGuard guard{*this};
            if (cell && max_iter > 0)
            {
                batch.single_step = !resident;
                resident = true;
            }
            policies = device_policies_(cell);
            resident &= std::ranges::all_of(policies, [](const auto& policy) { return static_cast<bool>(policy); });
        }
        ProjectedGradient* projected = projected_gradient_();
        if (projected)
        {
            // Unpredicated extensions must see exactly the committed steps.
            batch.single_step = !resident;
            resident = max_iter > 0;
            projected->prepare(frame, {context, backend_->frame()});
        }
        if (resident)
            arm_(batch, retain_trace);
        this->backend_->prepare_run();
        // Enqueue only: the line search judges the trial on the device, the
        // force fault included.
        opt.reeval_forces = [this] {
            const int phase = slot_of(ATV::minimizer::Phase::force);
            this->backend_->execute_phases(0, phase, phase + 1);
        };
        opt.trial_graph_key = [this]() -> std::optional<std::uint64_t> {
            std::uint64_t key = 0;
            for (const auto& op : this->plan_.slots[slot_of(ATV::minimizer::Phase::force)].ops)
            {
                if (op.scheduling == Scheduling::deferrable || op.frequency > 1 || !op.component->graph_capturable())
                    return std::nullopt;
                key = key * 31 + op.component->graph_epoch();
            }
            return key;
        };
        // The initial state is written as step 0; iteration s ends at completed
        // iteration s + 1. Thermo prints the budget's last iteration whatever
        // the cadence (`samples_final_step`).
        this->backend_->setup_output(0);
        this->backend_->set_report_step(max_iter - 1);
        BigInt iters = 0;
        bool stopped = false;
        if (!resident)
        {
            for (BigInt s = 0; s < max_iter; ++s)
            {
                this->mutable_outer_status().reset();
                step_once(s);
                ++iters;
                if (this->poll_criteria_(s) != Verdict::Continue)
                {
                    stopped = true;
                    break;
                }
            }
        }
        else
        {
            std::tie(iters, stopped) = run_resident_(batch, policies, max_iter);
        }
        if (projected)
            projected->finish(frame, {context, backend_->frame()});
        this->backend_->set_report_step(-1);
        // A stop before the iteration budget forces output of the final state
        // (dumps and thermo, each unless already written). The verdict is
        // host-side already; this enqueues device work and reads nothing back.
        if (stopped)
            this->backend_->final_output(iters);
        opt.batch = nullptr;
        teardown_pass(frame);
        return iters;
    }
    catch (...)
    {
        // The backend ledger owns partial builds and reverse destruction.
        if (this->backend_)
            ATV::detail::cleanup("cuda::minimizer::Minimize", [&] { this->backend_->shutdown(); });
        this->built_plugins_.clear();
        throw;
    }
}

} // namespace ATV::cuda::minimizer
