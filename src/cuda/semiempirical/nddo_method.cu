/// @file cuda/semiempirical/nddo_method.cu
/// @brief The SCF loop shared by the CUDA AM1, RM1, MNDO and PM3 drivers.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/cleanup.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/compat/cuda.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "result_units.cuh"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ATV::cuda::semiempirical
{
namespace
{
#ifndef ATV_GPU_HIP
// One idle restricted ion per host thread. Only a destroyed method may
// donate storage. A live method always has exclusive use of its streams,
// library handles, matrix buffers and both graph executables.
struct IdleIon
{
    IdleIon() = default;
    IdleIon(const IdleIon&) = delete;
    IdleIon& operator=(const IdleIon&) = delete;

    CUcontext context = nullptr;
    unsigned long long id = 0;
    std::unique_ptr<cuda::Backend> backend;
    std::unique_ptr<internal::NddoWorkspace> workspace;
    Plan<cuda::Component> idle_plan;

    [[nodiscard]] bool matches_context() const
    {
        CUcontext current = nullptr;
        unsigned long long current_id = 0;
        return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr && current == context &&
               cuCtxGetId(current, &current_id) == CUDA_SUCCESS && current_id == id;
    }

    void clear() noexcept
    {
        if (!backend)
            return;
        // The host thread can have selected another device before exit.
        const bool pushed = !matches_context() && cuCtxPushCurrent(context) == CUDA_SUCCESS;
        ATV::detail::cleanup("CUDA AM1 cached neighbors",
                             [&] { workspace->standalone_neighbors.destroy(backend->context(), backend->frame()); });
        workspace.reset();
        ATV::detail::cleanup("CUDA AM1 cached backend", [&] { backend->shutdown(); });
        backend.reset();
        if (pushed)
        {
            CUcontext previous = nullptr;
            cuCtxPopCurrent(&previous);
        }
    }

    ~IdleIon() { clear(); }
};

thread_local IdleIon idle_ion;

__global__ void continue_spin_scf(const internal::NddoMetrics* metrics, int cap, cudaGraphConditionalHandle loop)
{
    cudaGraphSetConditional(
        loop, static_cast<unsigned int>(metrics->failed == 0 && metrics->converged == 0 && metrics->iterations < cap));
}
#endif
constexpr bool kStandaloneFp64 =
    cuda::kPrecisionMode == cuda::PrecisionMode::Double && std::is_same_v<StorageReal, double>;
} // namespace

NddoMethod::NddoMethod(ATV::semiempirical::SemiEmpiricalMethod method, int charge, int multiplicity)
    : NddoMethod(NddoControls(method, charge, multiplicity))
{
}
NddoMethod::NddoMethod(const NddoControls& controls)
    : NddoControls(controls), workspace_(std::make_unique<internal::NddoWorkspace>(method(), charge()))
{
    const auto* const name = ATV::semiempirical::nddo_method_name(method());
    const int mult = multiplicity();
    if (mult < 1)
        throw std::invalid_argument(std::string("CUDA ") + name + " requires positive multiplicity");
    if (charge() != 0 && method() != ATV::semiempirical::SemiEmpiricalMethod::AM1)
        throw std::invalid_argument(std::string("CUDA ") + name + " requires zero charge");
    if (mult > 1 && method() != ATV::semiempirical::SemiEmpiricalMethod::AM1)
    {
        throw std::invalid_argument(std::string("CUDA ") + name +
                                    " supports closed-shell molecules only; use AM1 for an open "
                                    "shell");
    }
    // Each unpaired electron needs a distinct spatial orbital.
    if (mult - 1 > internal::NddoWorkspace::kMaxUhfOrbitals)
        throw std::invalid_argument("CUDA NDDO multiplicity exceeds the UHF orbital capacity");
    if ((charge() != 0 || mult > 1) && !kStandaloneFp64)
        throw std::invalid_argument("CUDA charged or unrestricted AM1 requires FP64 Frame storage");
    workspace_->unpaired = mult - 1;
    start_();
    for (int i = 0; i < 4; ++i)
        this->on(static_cast<ATV::nddo::Phase>(i)).add_ref(workspace_->stages[i]);
    this->add_criterion_ref(workspace_->criterion);
    cuda::Driver<ATV::nddo::Phase>::build();
}
NddoMethod::NddoMethod(const NddoMethod& o)
    : NddoMethod([&]() -> const NddoControls& {
          if (!o.workspace_)
              throw std::logic_error("Cannot copy a moved-from CUDA NDDO method");
          return o;
      }())
{
}
// NOLINTNEXTLINE(bugprone-exception-escape): moving a method while its loop dispatches has to end the program
NddoMethod::NddoMethod(NddoMethod&& o) noexcept
    : cuda::Driver<ATV::nddo::Phase>([&]() -> cuda::Driver<ATV::nddo::Phase>&& {
          if (o.active_ || o.attached_)
              throw std::logic_error("Cannot move an attached CUDA NDDO");
          // Detach the idle host boundary before core moves its borrowed plan.
          // Scientific workspace and accepted density remain method-owned.
          o.release_backend_();
          return std::move(o);
      }()),
      NddoControls(o), workspace_(std::move(o.workspace_)), last_stream_(o.last_stream_),
      energy_scale_(o.energy_scale_), standalone_atoms_(o.standalone_atoms_)
{
    if (this->backend_)
        this->backend_->load(this->plan());
    o.last_stream_ = nullptr;
    o.standalone_atoms_ = 0;
}
NddoMethod::~NddoMethod()
{
#ifndef ATV_GPU_HIP
    if (this->backend_ && workspace_ && charge() != 0 && multiplicity() == 1 && workspace_->graph &&
        workspace_->response_graph && !workspace_->checks && workspace_->policies.empty())
    {
        ATV::detail::cleanup("CUDA AM1 resource reuse", [&] {
            CUcontext owner = nullptr;
            unsigned long long id = 0;
            auto* stream = static_cast<cudaStream_t>(this->backend_->context().stream);
            if (cuStreamGetCtx(stream, &owner) != CUDA_SUCCESS || cuCtxGetId(owner, &id) != CUDA_SUCCESS)
                return;
            this->backend_->sync();
            this->destroy_borrowed_(this->backend_->context(), this->backend_->frame());
            idle_ion.clear();
            this->backend_->load(idle_ion.idle_plan);
            idle_ion.context = owner;
            idle_ion.id = id;
            idle_ion.backend = std::move(this->backend_);
            idle_ion.workspace = std::move(workspace_);
        });
    }
#endif
    ATV::detail::cleanup("cuda::semiempirical::NddoMethod", [&] { release_backend_(); });
}
void NddoMethod::start_()
{
    if (!workspace_)
        throw std::logic_error("Cannot run a moved-from CUDA NDDO");
    if (active_)
        throw std::logic_error("CUDA NDDO solve is already active");
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};
    workspace_->result.iterations = 0;
    invalidate_results();
}
void NddoMethod::invalidate_results() noexcept
{
    if (!workspace_)
        return;
    this->status_.converged = false;
    // Retain iteration diagnostics on SCF failure. Frame rejection after a
    // successful evaluation must also withdraw its iteration count.
    if (workspace_->result.converged)
        workspace_->result.iterations = 0;
    workspace_->clear_result();
}
void NddoMethod::release_backend_()
{
    if (workspace_)
        workspace_->invalidate_graph();
    std::exception_ptr failure;
    auto cleanup = [&](auto&& operation) {
        try
        {
            operation();
        }
        catch (...)
        {
            if (!failure)
                failure = std::current_exception();
        }
    };
    if (this->backend_)
    {
        cleanup([&] { this->backend_->sync(); });
        cleanup([&] { this->destroy_borrowed_(this->backend_->context(), this->backend_->frame()); });
        cleanup([&] { workspace_->standalone_neighbors.destroy(this->backend_->context(), this->backend_->frame()); });
        cleanup([&] { this->backend_->shutdown(); });
        this->backend_.reset();
    }
    standalone_atoms_ = 0;
    last_stream_ = nullptr;
    if (failure)
        std::rethrow_exception(failure);
}
void NddoMethod::shutdown()
{
    this->require_mutable_();
    if (active_ || attached_)
        throw std::logic_error("Cannot shut down an attached CUDA NDDO");
    std::exception_ptr failure;
    try
    {
        release_backend_();
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    if (workspace_)
        workspace_->release();
    this->status_.reset();
    try
    {
        cuda::Driver<ATV::nddo::Phase>::shutdown();
    }
    catch (...)
    {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}
void NddoMethod::standalone_(const cpu::Frame& frame)
{
    if (attached_)
        throw std::logic_error("A mounted CUDA NDDO runs through its parent");
    if (!kStandaloneFp64)
        throw std::invalid_argument("CUDA NDDO requires FP64 host and device Frame storage");
    if (frame.nlocal() <= 0 || frame.nghost() != 0)
        throw std::invalid_argument("CUDA NDDO requires a nonempty complete molecule");
    const int count = frame.nlocal();
#ifndef ATV_GPU_HIP
    if (!this->backend_ && !workspace_->matrices && charge() != 0 && multiplicity() == 1 && idle_ion.workspace &&
        idle_ion.workspace->charge == charge() && idle_ion.workspace->n_atoms == count && idle_ion.matches_context())
    {
        // Only the allocations move. The new owner's accepted and pending
        // flags stay false, so prepare() starts from the diagonal guess.
        // ensure() still validates the species, AO layout and cell below.
        auto& storage = static_cast<internal::NddoStorage&>(*workspace_);
        std::swap(storage, static_cast<internal::NddoStorage&>(*idle_ion.workspace));
        this->backend_ = std::move(idle_ion.backend);
        idle_ion.workspace.reset();
        this->backend_->load(this->plan());
        workspace_->result.mulliken_charges.resize(count);
        workspace_->result.forces_ev_a.reserve(3 * static_cast<std::size_t>(count));
        standalone_atoms_ = count;
    }
#endif
    if (!this->backend_ || standalone_atoms_ != count)
    {
        release_backend_();
        this->backend_ = std::make_unique<cuda::Backend>();
        try
        {
            this->backend_->init();
            this->backend_->load(this->plan());
            this->backend_->materialize(frame);
            standalone_atoms_ = count;
        }
        catch (...)
        {
            ATV::detail::cleanup("cuda::semiempirical::NddoMethod", [&] { release_backend_(); });
            throw;
        }
    }
    else
    {
        auto* const stream = static_cast<cudaStream_t>(this->backend_->context().stream);
        auto& device = this->backend_->frame();
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(double);
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(device.atoms.x, frame.span(kAtom_x).data(), bytes, cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(device.atoms.y, frame.span(kAtom_y).data(), bytes, cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(device.atoms.z, frame.span(kAtom_z).data(), bytes, cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(device.atoms.atomic_number, frame.span(kAtom_atomic_number).data(),
                                       count * sizeof(int), cudaMemcpyHostToDevice, stream));
        double cell[9];
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                cell[i * 3 + j] = frame.box.cell()(i, j);
        }
        ATV_CUDA_CHECK(cudaMemcpyAsync(device.box, cell, sizeof(cell), cudaMemcpyHostToDevice, stream));
        // The local cell buffer must outlive the asynchronous upload.
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto& ctx = this->backend_->context();
    ctx.exec.forces_requested = false;
    ctx.exec.stress_requested = false;
    workspace_->ensure(this->backend_->frame(), static_cast<cudaStream_t>(ctx.stream),
                       /*trial_evaluation=*/false, /*standalone=*/true);
    if (!ctx.md.pair_list)
        workspace_->standalone_neighbors.build(ctx, this->backend_->frame());
    this->build_borrowed_(ctx, this->backend_->frame());
    if (multiplicity() == 1)
    {
        workspace_->setup(this->backend_->frame(), static_cast<cudaStream_t>(ctx.stream), this->plan(), max_iter(),
                          this->criteria_);
    }
    last_stream_ = ctx.stream;
}
void NddoMethod::build(const cpu::Frame& frame)
{
    start_();
    if (ATV::units::needs_conversion(frame, "electronic"))
    {
        auto native = ATV::units::convert(frame, "electronic");
        build(native);
        return;
    }
    standalone_(frame);
}

int NddoMethod::solve_(cuda::Context& ctx, cuda::Frame& frame, int budget, bool accumulate)
{
    const int cap = budget < 0 ? max_iter() : std::min(max_iter(), budget);
    if (ctx.exec.stress_requested)
        throw std::invalid_argument("CUDA NDDO does not provide system stress");
    if (cap == 0)
        throw std::runtime_error("CUDA NDDO zero SCF iteration budget");
    const ATV::detail::ScopeExit restore([this, &ctx, loop = ctx.loop, lock = this->mutation_lock_] {
        ctx.loop = loop;
        active_ = false;
        this->launching_ = false;
        this->mutation_lock_ = lock;
    });
    active_ = true;
    this->launching_ = true;
    this->mutation_lock_ = &this->launching_;
    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    last_stream_ = ctx.stream;
    if (!accumulate)
        workspace_->standalone_neighbors.launch(ctx, frame);
    workspace_->criterion.set_tolerances(density_tol(), energy_tol());
    if (multiplicity() == 1)
        return workspace_->solve(*this, ctx, frame, cap, accumulate);
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    if (accumulate)
        workspace_->ensure(frame, stream, ctx.exec.trial_evaluation);
    workspace_->prepare(frame, ctx, cap);
    const auto publish = [&] {
        if (ctx.exec.forces_requested)
            workspace_->compute_forces(frame, stream);
        workspace_->publish(frame, stream, accumulate);
    };
    if (multiplicity() > 1)
    {
#ifdef ATV_GPU_HIP
        // Stream order protects the pinned flags until their callback returns.
        // A second chunk can run while the host retires the first.
        struct Window
        {
            std::mutex mutex;
            std::condition_variable space;
            internal::NddoMetrics* flags;
            int pending = 0;
            bool stopped = false;
        } window{{}, {}, workspace_->host_metrics};
        auto retire = [](void* data) noexcept {
            auto& w = *static_cast<Window*>(data);
            std::lock_guard lock(w.mutex);
            w.stopped |= w.flags->failed || w.flags->converged;
            --w.pending;
            w.space.notify_one();
        };
        int submitted = 0;
        try
        {
            while (submitted < cap)
            {
                {
                    std::unique_lock lock(window.mutex);
                    window.space.wait(lock, [&] { return window.stopped || window.pending < 2; });
                    if (window.stopped)
                        break;
                    ++window.pending;
                }
                const int end = submitted + std::min(4, cap - submitted);
                for (; submitted < end; ++submitted)
                {
                    this->step_borrowed_(ctx, frame, submitted);
                    workspace_->criterion.judge_spins(stream);
                }
                ATV_CUDA_CHECK(cudaMemcpyAsync(&window.flags->failed, &workspace_->metrics->failed, 2 * sizeof(int),
                                               cudaMemcpyDeviceToHost, stream));
                ATV_CUDA_CHECK(hipLaunchHostFunc(stream, retire, &window));
            }
            // Keep the callback target alive even if publication throws.
            std::unique_lock lock(window.mutex);
            window.space.wait(lock, [&] { return window.pending == 0; });
        }
        catch (...)
        {
            cudaStreamSynchronize(stream);
            throw;
        }
#else
        // Density planes rotate on commit. Capture the current addresses and
        // tolerances once per standalone solve, before launching the loop.
        struct SpinLoop
        {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            SpinLoop() = default;
            SpinLoop(const SpinLoop&) = delete;
            SpinLoop& operator=(const SpinLoop&) = delete;
            ~SpinLoop()
            {
                if (exec)
                    cudaGraphExecDestroy(exec);
                if (graph)
                    cudaGraphDestroy(graph);
            }
        } scf;
        ATV_CUDA_CHECK(cudaGraphCreate(&scf.graph, 0));
        cudaGraphConditionalHandle loop = 0;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&loop, scf.graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = loop;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        ATV_CUDA_CHECK(cudaGraphAddNode(&node, scf.graph, nullptr, nullptr, 0, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal));
        cudaGraph_t captured = nullptr;
        try
        {
            this->step_borrowed_(ctx, frame, 0);
            workspace_->criterion.judge_spins(stream);
            continue_spin_scf<<<1, 1, 0, stream>>>(workspace_->metrics, cap, loop);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        catch (...)
        {
            cudaStreamEndCapture(stream, &captured);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&scf.exec, scf.graph, 0));
        ATV_CUDA_CHECK(cudaGraphLaunch(scf.exec, stream));
#endif
        publish();
        // The criterion reads the exact iteration count from device metrics.
        this->poll_criteria_(0, frame, ctx);
    }
    else
    {
        for (int i = 0; i < cap; ++i)
        {
            this->step_borrowed_(ctx, frame, i);
            if (this->poll_criteria_(i, frame, ctx) != Verdict::Continue)
                break;
        }
    }
    if (!this->converged())
        throw std::runtime_error("CUDA NDDO SCF did not converge or encountered invalid data");
    if (multiplicity() == 1)
        publish();
    if (!accumulate && ctx.exec.forces_requested)
        cuda::throw_if_force_fault(frame);
    workspace_->result.converged = true;
    return workspace_->result.iterations;
}
ATV::semiempirical::NDDOResult& NddoMethod::run_host_(const cpu::Frame& frame, bool force_request)
{
    standalone_(frame);
    auto& ctx = this->backend_->context();
    ctx.exec.forces_requested = force_request;
    EvaluationTransaction::Scope evaluation(*ctx.exec.evaluation_transaction);
    try
    {
        if (force_request)
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(this->backend_->frame().force_fault, 0, sizeof(cuda::ForceFault),
                                           static_cast<cudaStream_t>(ctx.stream)));
        }
        solve_(ctx, this->backend_->frame(), -1, false);
        last_result();
        ctx.exec.evaluation_transaction->enlist(*this);
        workspace_->stage(static_cast<cudaStream_t>(ctx.stream));
        evaluation.accept();
    }
    catch (...)
    {
        discard_evaluation();
        // Drain pending work without replacing the original solve failure.
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream));
        throw;
    }
    energy_scale_ = internal::energy_per_ev(frame);
    return workspace_->result;
}
ATV::semiempirical::NDDOResult& NddoMethod::calc_energy(const cpu::Frame& frame)
{
    start_();
    if (ATV::units::needs_conversion(frame, "electronic"))
    {
        auto native = ATV::units::convert(frame, "electronic");
        auto& result = run_host_(native, false);
        energy_scale_ = internal::energy_per_ev(frame);
        return result;
    }
    return run_host_(frame, false);
}
ATV::semiempirical::NDDOResult& NddoMethod::calc_energy(cpu::Frame& frame)
{
    start_();
    if (ATV::units::needs_conversion(frame, "electronic"))
    {
        auto& result =
            ATV::units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) -> ATV::semiempirical::NDDOResult& {
                return calc_energy(native);
            });
        energy_scale_ = internal::energy_per_ev(frame);
        return result;
    }
    auto& result = run_host_(frame, false);
    frame.meta.get(kEnergy) = result.total_energy_ev;
    frame.meta.get(kEnergyElectronic) = result.total_energy_ev;
    auto q = frame.span(kAtom_charge);
    for (int i = 0; i < frame.nlocal(); ++i)
        q[i] = result.mulliken_charges[i];
    return result;
}
ATV::semiempirical::NDDOResult& NddoMethod::calc_forces(cpu::Frame& frame)
{
    start_();
    if (ATV::units::needs_conversion(frame, "electronic"))
    {
        auto& result =
            ATV::units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) -> ATV::semiempirical::NDDOResult& {
                return calc_forces(native);
            });
        energy_scale_ = internal::energy_per_ev(frame);
        return result;
    }
    auto& result = run_host_(frame, true);
    frame.meta.get(kEnergy) = result.total_energy_ev;
    frame.meta.get(kEnergyElectronic) = result.total_energy_ev;
    auto q = frame.span(kAtom_charge);
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        q[i] = result.mulliken_charges[i];
        fx[i] = result.forces_ev_a[3 * i];
        fy[i] = result.forces_ev_a[3 * i + 1];
        fz[i] = result.forces_ev_a[3 * i + 2];
    }
    return result;
}
const ATV::semiempirical::NDDOResult& NddoMethod::last_result() const
{
    if (!workspace_)
        throw std::logic_error("Moved-from CUDA NDDO");
    try
    {
        auto* stream = static_cast<cudaStream_t>(last_stream_);
        if (workspace_->result.converged && !workspace_->results_on_host)
            workspace_->download_orbitals(stream);
        workspace_->download(stream);
    }
    catch (...)
    {
        workspace_->discard();
        throw;
    }
    return workspace_->result;
}
double NddoMethod::last_energy() const
{
    return has_result_() ? workspace_->result.total_energy_ev * energy_scale_
                         : std::numeric_limits<double>::quiet_NaN();
}
double NddoMethod::last_heat_of_formation() const
{
    if (!has_result_())
        return std::numeric_limits<double>::quiet_NaN();
    return energy_scale_ * units::convert(workspace_->result.heat_of_formation_kcal_mol,
                                          units::PhysicalUnits::from_style("real").energy(),
                                          units::PhysicalUnits::from_style("electronic").energy());
}
std::span<const double> NddoMethod::last_charges() const
{
    if (!has_result_())
        return {};
    return last_result().mulliken_charges;
}
int NddoMethod::last_scc_iterations() const { return workspace_ ? workspace_->result.iterations : 0; }
bool NddoMethod::has_result_() const noexcept { return workspace_ && workspace_->result.converged; }
void NddoMethod::commit_evaluation() noexcept
{
    if (workspace_)
        workspace_->commit();
}
void NddoMethod::discard_evaluation() noexcept
{
    this->status_.converged = false;
    if (workspace_)
        workspace_->discard();
}
bool NddoMethod::has_density() const noexcept { return workspace_ && workspace_->accepted; }
bool NddoMethod::built() const noexcept { return workspace_ && (workspace_->matrices != nullptr); }
bool NddoMethod::supports_input_changes(InputChange changes) const
{
    return std::ranges::all_of(this->plan_.components(),
                               [&](const auto* component) { return component->supports_input_changes(changes); });
}
void NddoMethod::invalidate_inputs(InputChange changes, cuda::Context& ctx, cuda::Frame& frame)
{
    workspace_->accepted = false;
    workspace_->discard();
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    workspace_->ensure(frame, stream, ctx.exec.trial_evaluation);
    workspace_->setup(frame, stream, this->plan(), max_iter(), this->criteria_);
    for (auto* component : this->plan_.components())
        component->invalidate_inputs(changes, {ctx, frame});
}

void NddoMethod::build_on(cuda::Context& ctx, cuda::Frame& frame)
{
    if (!workspace_)
        throw std::logic_error("Moved-from CUDA NDDO");
    if (charge() != 0)
        throw std::invalid_argument("CUDA charged AM1 requires standalone calc_energy or calc_forces");
    if (multiplicity() > 1)
    {
        throw std::invalid_argument("CUDA unrestricted NDDO requires "
                                    "standalone calc_energy or calc_forces");
    }
    if (active_ || (attached_ && attached_ != &ctx))
        throw std::logic_error("CUDA NDDO is already attached");
    start_();
    release_backend_();
    workspace_->attach(*this, ctx, frame);
}
void NddoMethod::retrieve_nested(cuda::Context& ctx) { workspace_->retrieve(*this, ctx, true); }
void NddoMethod::destroy_on(cuda::Context& ctx, cuda::Frame& frame)
{
    if (!attached_)
        return;
    if (attached_ != &ctx)
        throw std::logic_error("CUDA NDDO parent mismatch");
    const ATV::detail::ScopeExit detach([this] {
        attached_ = nullptr;
        last_stream_ = nullptr;
    });
    workspace_->invalidate_graph();
    std::exception_ptr failure;
    try
    {
        ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
        workspace_->retrieve(*this, ctx, false);
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    try
    {
        this->destroy_borrowed_(ctx, frame);
    }
    catch (...)
    {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}
BigInt NddoMethod::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget)
{
    start_();
    if (attached_ != &ctx)
        throw std::logic_error("CUDA NDDO was not built on this parent");
    energy_scale_ = internal::energy_per_ev(ctx);
    try
    {
        const int iterations = solve_(ctx, frame, ATV::detail::iteration_cap(budget), true);
        return iterations;
    }
    catch (...)
    {
        discard_evaluation();
        // Drain pending work without replacing the original solve failure.
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream));
        throw;
    }
}
} // namespace ATV::cuda::semiempirical
