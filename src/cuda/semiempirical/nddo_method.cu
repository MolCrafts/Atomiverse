/// @file cuda/semiempirical/nddo_method.cu
/// @brief The SCF loop shared by the CUDA AM1, RM1, MNDO and PM3 drivers.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/units/frame.h"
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

namespace ATV::cuda::semiempirical {
namespace {
#ifndef ATV_GPU_HIP
__global__ void continue_spin_scf(const internal::NddoMetrics* metrics, int cap,
                                  cudaGraphConditionalHandle loop) {
    cudaGraphSetConditional(loop, !metrics->failed && !metrics->converged
                                      && metrics->iterations < cap);
}
#endif
constexpr bool kStandaloneFp64 =
    cuda::kPrecisionMode == cuda::PrecisionMode::Double
    && std::is_same_v<StorageReal, double>;
} // namespace

NddoMethod::NddoMethod(ATV::semiempirical::SemiEmpiricalMethod method, int q,
                       int mult, int cap, double dtol, double etol)
    : charge(q), multiplicity(mult), max_iter(cap), density_tol(dtol),
      energy_tol(etol),
      workspace_(std::make_unique<internal::NddoWorkspace>(method)) {
    const auto name = ATV::semiempirical::nddo_method_name(method);
    if (q != 0 || mult < 1)
        throw std::invalid_argument(
            std::string("CUDA ") + name
            + " requires zero charge and positive multiplicity");
    if (mult > 1 && method != ATV::semiempirical::SemiEmpiricalMethod::AM1)
        throw std::invalid_argument(
            std::string("CUDA ") + name
            + " supports closed-shell molecules only; use AM1 for an open "
              "shell");
    // Each unpaired electron needs a distinct spatial orbital.
    if (mult - 1 > internal::NddoWorkspace::kMaxUhfOrbitals)
        throw std::invalid_argument(
            "CUDA NDDO multiplicity exceeds the UHF orbital capacity");
    if (mult > 1 && !kStandaloneFp64)
        throw std::invalid_argument(
            "CUDA NDDO UHF requires FP64 Frame storage");
    workspace_->unpaired = mult - 1;
    start_();
    for (int i = 0; i < 4; ++i)
        this->on(static_cast<ATV::nddo::Phase>(i))
            .add_ref(workspace_->stages[i]);
    this->add_criterion_ref(workspace_->criterion);
    cuda::Driver<ATV::nddo::Phase>::build();
}
NddoMethod::NddoMethod(const NddoMethod& o)
    : NddoMethod(o.identity_(), o.charge, o.multiplicity, o.max_iter,
                 o.density_tol, o.energy_tol) {}
ATV::semiempirical::SemiEmpiricalMethod NddoMethod::identity_() const {
    if (!workspace_)
        throw std::logic_error("Cannot copy a moved-from CUDA NDDO method");
    return workspace_->method;
}
NddoMethod::NddoMethod(NddoMethod&& o)
    : cuda::Driver<ATV::nddo::Phase>([&]() -> NddoMethod&& {
          if (o.active_ || o.attached_)
              throw std::logic_error("Cannot move an attached CUDA NDDO");
          // Detach the idle host boundary before core moves its borrowed plan.
          // Scientific workspace and accepted density remain method-owned.
          o.release_backend_();
          return std::move(o);
      }()),
      charge(o.charge), multiplicity(o.multiplicity), max_iter(o.max_iter),
      density_tol(o.density_tol), energy_tol(o.energy_tol),
      workspace_(std::move(o.workspace_)), last_stream_(o.last_stream_),
      energy_scale_(o.energy_scale_), standalone_atoms_(o.standalone_atoms_) {
    if (this->backend_)
        this->backend_->load(this->plan());
    o.last_stream_ = nullptr;
    o.standalone_atoms_ = 0;
}
NddoMethod::~NddoMethod() {
    try {
        release_backend_();
    } catch (...) {
        // release_backend_ attempts all cleanup before reporting an error.
        // Destruction cannot propagate it; explicit shutdown remains observable.
    }
}
void NddoMethod::start_() {
    if (!workspace_)
        throw std::logic_error("Cannot run a moved-from CUDA NDDO");
    if (active_)
        throw std::logic_error("CUDA NDDO solve is already active");
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};
    workspace_->result.converged = false;
    workspace_->result.iterations = 0;
    workspace_->result.forces_ev_a.clear();
    if (max_iter <= 0)
        throw std::invalid_argument(
            "CUDA NDDO requires a positive SCF iteration budget");
    if (!std::isfinite(density_tol) || density_tol <= 0
        || !std::isfinite(energy_tol) || energy_tol <= 0)
        throw std::invalid_argument(
            "CUDA NDDO requires positive finite SCF controls");
}
void NddoMethod::release_backend_() {
#ifndef ATV_GPU_HIP
    if (workspace_)
        workspace_->invalidate_graph();
#endif
    std::exception_ptr failure;
    auto cleanup = [&](auto&& operation) {
        try {
            operation();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    };
    if (this->backend_) {
        cleanup([&] { this->backend_->sync(); });
        cleanup([&] {
            this->destroy_borrowed_(this->backend_->context(),
                                    this->backend_->frame());
        });
        cleanup([&] { this->backend_->shutdown(); });
        this->backend_.reset();
    }
    standalone_atoms_ = 0;
    last_stream_ = nullptr;
    if (failure)
        std::rethrow_exception(failure);
}
void NddoMethod::shutdown() {
    this->require_mutable_();
    if (active_ || attached_)
        throw std::logic_error("Cannot shut down an attached CUDA NDDO");
    std::exception_ptr failure;
    try {
        release_backend_();
    } catch (...) {
        failure = std::current_exception();
    }
    if (workspace_)
        workspace_->release();
    this->status_.reset();
    try {
        cuda::Driver<ATV::nddo::Phase>::shutdown();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}
void NddoMethod::standalone_(const cpu::Frame& frame) {
    if (attached_)
        throw std::logic_error("A mounted CUDA NDDO runs through its parent");
    if (!kStandaloneFp64)
        throw std::invalid_argument(
            "CUDA NDDO requires FP64 host and device Frame storage");
    if (frame.nlocal() <= 0 || frame.nghost() != 0)
        throw std::invalid_argument(
            "CUDA NDDO requires a nonempty complete molecule");
    const int count = static_cast<int>(frame.nlocal());
    if (!this->backend_ || standalone_atoms_ != count) {
        release_backend_();
        this->backend_ = std::make_unique<cuda::Backend>();
        try {
            this->backend_->init();
            this->backend_->load(this->plan());
            this->backend_->materialize(frame);
            standalone_atoms_ = count;
        } catch (...) {
            try {
                release_backend_();
            } catch (...) {
                // Keep the original initialization/materialization failure.
            }
            throw;
        }
    } else {
        const auto stream =
            static_cast<cudaStream_t>(this->backend_->context().stream);
        auto& device = this->backend_->frame();
        const std::size_t bytes =
            static_cast<std::size_t>(count) * sizeof(double);
        ATV_CUDA_CHECK(cudaMemcpyAsync(device.atoms.x,
                                       frame.span(kAtom_x).data(), bytes,
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(device.atoms.y,
                                       frame.span(kAtom_y).data(), bytes,
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(device.atoms.z,
                                       frame.span(kAtom_z).data(), bytes,
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(
            device.atoms.atomic_number, frame.span(kAtom_atomic_number).data(),
            count * sizeof(int), cudaMemcpyHostToDevice, stream));
        double cell[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cell[i * 3 + j] = frame.box.cell()(i, j);
        ATV_CUDA_CHECK(cudaMemcpyAsync(device.box, cell, sizeof(cell),
                                       cudaMemcpyHostToDevice, stream));
        // The local cell buffer must outlive the asynchronous upload.
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    auto& ctx = this->backend_->context();
    ctx.exec.forces_requested = false;
    ctx.exec.stress_requested = false;
    workspace_->ensure(this->backend_->frame(),
                       static_cast<cudaStream_t>(ctx.stream));
    this->build_borrowed_(ctx, this->backend_->frame());
#ifndef ATV_GPU_HIP
    if (multiplicity == 1)
        workspace_->setup(this->backend_->frame(),
                          static_cast<cudaStream_t>(ctx.stream), this->plan(),
                          max_iter, this->criteria_);
#endif
    last_stream_ = ctx.stream;
}
void NddoMethod::build(const cpu::Frame& frame) {
    if (ATV::units::needs_conversion(frame, "electronic")) {
        auto native = ATV::units::convert(frame, "electronic");
        build(native);
        return;
    }
    start_();
    standalone_(frame);
}

int NddoMethod::solve_(cuda::Context& ctx, cuda::Frame& frame, int budget,
                       bool accumulate) {
    const int cap = budget < 0 ? max_iter : std::min(max_iter, budget);
    if (ctx.exec.stress_requested)
        throw std::invalid_argument("CUDA NDDO does not provide system stress");
    if (cap == 0)
        throw std::runtime_error("CUDA NDDO zero SCF iteration budget");
    struct Restore {
        NddoMethod& method;
        cuda::Context& ctx;
        cuda::LoopServices loop;
        const bool* lock;
        ~Restore() {
            ctx.loop = loop;
            method.active_ = false;
            method.launching_ = false;
            method.mutation_lock_ = lock;
        }
    } restore{*this, ctx, ctx.loop, this->mutation_lock_};
    active_ = true;
    this->launching_ = true;
    this->mutation_lock_ = &this->launching_;
    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    last_stream_ = ctx.stream;
    workspace_->criterion.density_tol = density_tol;
    workspace_->criterion.energy_tol = energy_tol;
#ifndef ATV_GPU_HIP
    if (multiplicity == 1)
        return workspace_->solve(*this, ctx, frame, cap, accumulate);
#endif
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (accumulate)
        workspace_->ensure(frame, stream, ctx.exec.trial_evaluation);
    workspace_->prepare(frame, stream, cap);
    const auto publish = [&] {
        if (ctx.exec.forces_requested)
            workspace_->compute_forces(frame, stream);
        workspace_->publish(frame, stream, accumulate);
    };
    if (multiplicity > 1) {
#ifdef ATV_GPU_HIP
        // Stream order protects the pinned flags until their callback returns.
        // A second chunk can run while the host retires the first.
        struct Window {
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
        try {
            while (submitted < cap) {
                {
                    std::unique_lock lock(window.mutex);
                    window.space.wait(lock, [&] {
                        return window.stopped || window.pending < 2;
                    });
                    if (window.stopped)
                        break;
                    ++window.pending;
                }
                const int end = submitted + std::min(4, cap - submitted);
                for (; submitted < end; ++submitted) {
                    this->step_borrowed_(ctx, frame, submitted);
                    workspace_->criterion.judge_spins(stream);
                }
                ATV_CUDA_CHECK(cudaMemcpyAsync(
                    &window.flags->failed, &workspace_->metrics->failed,
                    2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
                ATV_CUDA_CHECK(hipLaunchHostFunc(stream, retire, &window));
            }
            // Keep the callback target alive even if publication throws.
            std::unique_lock lock(window.mutex);
            window.space.wait(lock, [&] { return window.pending == 0; });
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
#else
        // Density planes rotate on commit. Capture the current addresses and
        // tolerances once per standalone solve, before launching the loop.
        struct SpinLoop {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ~SpinLoop() {
                if (exec)
                    cudaGraphExecDestroy(exec);
                if (graph)
                    cudaGraphDestroy(graph);
            }
        } scf;
        ATV_CUDA_CHECK(cudaGraphCreate(&scf.graph, 0));
        cudaGraphConditionalHandle loop;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &loop, scf.graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = loop;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t node;
        ATV_CUDA_CHECK(
            cudaGraphAddNode(&node, scf.graph, nullptr, nullptr, 0, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
            cudaStreamCaptureModeThreadLocal));
        cudaGraph_t captured = nullptr;
        try {
            this->step_borrowed_(ctx, frame, 0);
            workspace_->criterion.judge_spins(stream);
            continue_spin_scf<<<1, 1, 0, stream>>>(workspace_->metrics, cap,
                                                   loop);
            ATV_CUDA_CHECK(cudaGetLastError());
        } catch (...) {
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
    } else {
        for (int i = 0; i < cap; ++i) {
            this->step_borrowed_(ctx, frame, i);
            if (this->poll_criteria_(i, frame, ctx) != Verdict::Continue)
                break;
        }
    }
    if (!this->converged())
        throw std::runtime_error(
            "CUDA NDDO SCF did not converge or encountered invalid data");
    if (multiplicity == 1)
        publish();
    if (!accumulate && ctx.exec.forces_requested)
        cuda::throw_if_force_fault(frame);
    workspace_->result.converged = true;
    return workspace_->result.iterations;
}
ATV::semiempirical::NDDOResult& NddoMethod::run_host_(const cpu::Frame& frame,
                                                      bool force_request) {
    if (ATV::units::needs_conversion(frame, "electronic")) {
        auto native = ATV::units::convert(frame, "electronic");
        auto& result = run_host_(native, force_request);
        energy_scale_ = internal::energy_per_ev(frame);
        return result;
    }
    start_();
    standalone_(frame);
    auto& ctx = this->backend_->context();
    ctx.exec.forces_requested = force_request;
    EvaluationTransaction::Scope evaluation(*ctx.exec.evaluation_transaction);
    try {
        if (force_request)
            ATV_CUDA_CHECK(
                cudaMemsetAsync(this->backend_->frame().force_fault, 0,
                                sizeof(cuda::ForceFault),
                                static_cast<cudaStream_t>(ctx.stream)));
        solve_(ctx, this->backend_->frame(), -1, false);
        workspace_->download(static_cast<cudaStream_t>(ctx.stream));
        ctx.exec.evaluation_transaction->enlist(*this);
        workspace_->stage(static_cast<cudaStream_t>(ctx.stream));
        evaluation.accept();
    } catch (...) {
        discard_evaluation();
        // Drain pending work without replacing the original solve failure.
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream));
        throw;
    }
    energy_scale_ = internal::energy_per_ev(frame);
    return workspace_->result;
}
ATV::semiempirical::NDDOResult&
NddoMethod::calc_energy(const cpu::Frame& frame) {
    return run_host_(frame, false);
}
ATV::semiempirical::NDDOResult& NddoMethod::calc_energy(cpu::Frame& frame) {
    if (ATV::units::needs_conversion(frame, "electronic")) {
        auto& result = ATV::units::evaluate_in(
            frame, "electronic",
            [&](cpu::Frame& native) -> ATV::semiempirical::NDDOResult& {
                return calc_energy(native);
            });
        energy_scale_ = internal::energy_per_ev(frame);
        return result;
    }
    auto& result = calc_energy(static_cast<const cpu::Frame&>(frame));
    frame.meta.get(kEnergy) = result.total_energy_ev;
    frame.meta.get(kEnergyElectronic) = result.total_energy_ev;
    auto q = frame.span(kAtom_charge);
    for (int i = 0; i < frame.nlocal(); ++i)
        q[i] = result.mulliken_charges[i];
    return result;
}
ATV::semiempirical::NDDOResult& NddoMethod::calc_forces(cpu::Frame& frame) {
    if (ATV::units::needs_conversion(frame, "electronic")) {
        auto& result = ATV::units::evaluate_in(
            frame, "electronic",
            [&](cpu::Frame& native) -> ATV::semiempirical::NDDOResult& {
                return calc_forces(native);
            });
        energy_scale_ = internal::energy_per_ev(frame);
        return result;
    }
    auto& result = run_host_(frame, true);
    frame.meta.get(kEnergy) = result.total_energy_ev;
    frame.meta.get(kEnergyElectronic) = result.total_energy_ev;
    auto q = frame.span(kAtom_charge);
    auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (int i = 0; i < frame.nlocal(); ++i) {
        q[i] = result.mulliken_charges[i];
        fx[i] = result.forces_ev_a[3 * i];
        fy[i] = result.forces_ev_a[3 * i + 1];
        fz[i] = result.forces_ev_a[3 * i + 2];
    }
    return result;
}
const ATV::semiempirical::NDDOResult& NddoMethod::last_result() const {
    if (!workspace_)
        throw std::logic_error("Moved-from CUDA NDDO");
    workspace_->download(static_cast<cudaStream_t>(last_stream_));
    return workspace_->result;
}
double NddoMethod::last_energy() const {
    return has_result_() ? workspace_->result.total_energy_ev * energy_scale_
                         : std::numeric_limits<double>::quiet_NaN();
}
double NddoMethod::last_heat_of_formation() const {
    if (!has_result_())
        return std::numeric_limits<double>::quiet_NaN();
    return energy_scale_
           * units::convert(
               workspace_->result.heat_of_formation_kcal_mol,
               units::PhysicalUnits::from_style("real").energy(),
               units::PhysicalUnits::from_style("electronic").energy());
}
std::span<const double> NddoMethod::last_charges() const {
    if (!has_result_())
        return {};
    return last_result().mulliken_charges;
}
int NddoMethod::last_scc_iterations() const {
    return workspace_ ? workspace_->result.iterations : 0;
}
bool NddoMethod::has_result_() const noexcept {
    return workspace_ && workspace_->result.converged;
}
void NddoMethod::commit_evaluation() noexcept {
    if (workspace_)
        workspace_->commit();
}
void NddoMethod::discard_evaluation() noexcept {
    this->status_.converged = false;
    if (workspace_)
        workspace_->discard();
}
bool NddoMethod::has_density() const noexcept {
    return workspace_ && workspace_->accepted;
}
bool NddoMethod::built() const noexcept {
    return workspace_ && workspace_->matrices;
}
bool NddoMethod::supports_input_changes(InputChange changes) const {
    for (auto* component : this->plan_.components())
        if (!component->supports_input_changes(changes))
            return false;
    return true;
}
void NddoMethod::invalidate_inputs(InputChange changes, cuda::Context& ctx,
                                   cuda::Frame& frame) {
    workspace_->accepted = false;
    workspace_->discard();
#ifndef ATV_GPU_HIP
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    workspace_->ensure(frame, stream, ctx.exec.trial_evaluation);
    workspace_->setup(frame, stream, this->plan(), max_iter, this->criteria_);
#endif
    for (auto* component : this->plan_.components())
        component->invalidate_inputs(changes, {ctx, frame});
}

void NddoMethod::build_on(cuda::Context& ctx, cuda::Frame& frame) {
    if (!workspace_)
        throw std::logic_error("Moved-from CUDA NDDO");
    if (multiplicity > 1)
        throw std::invalid_argument("CUDA unrestricted NDDO requires "
                                    "standalone calc_energy or calc_forces");
    if (active_ || (attached_ && attached_ != &ctx))
        throw std::logic_error("CUDA NDDO is already attached");
    release_backend_();
    workspace_->attach(*this, ctx, frame);
}
#ifndef ATV_GPU_HIP
void NddoMethod::retrieve_nested(cuda::Context& ctx) {
    workspace_->retrieve(*this, ctx, true);
}
#endif
void NddoMethod::destroy_on(cuda::Context& ctx, cuda::Frame& frame) {
    if (!attached_)
        return;
    if (attached_ != &ctx)
        throw std::logic_error("CUDA NDDO parent mismatch");
    struct Detach {
        NddoMethod& method;
        ~Detach() {
            method.attached_ = nullptr;
            method.last_stream_ = nullptr;
        }
    } detach{*this};
#ifndef ATV_GPU_HIP
    workspace_->invalidate_graph();
#endif
    std::exception_ptr failure;
    try {
        ATV_CUDA_CHECK(
            cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
#ifndef ATV_GPU_HIP
        workspace_->retrieve(*this, ctx, false);
#endif
    } catch (...) {
        failure = std::current_exception();
    }
    try {
        this->destroy_borrowed_(ctx, frame);
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}
int NddoMethod::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                                  int budget) {
    start_();
    if (attached_ != &ctx)
        throw std::logic_error("CUDA NDDO was not built on this parent");
    energy_scale_ = internal::energy_per_ev(ctx);
    try {
        const int iterations = solve_(ctx, frame, budget, true);
#ifdef ATV_GPU_HIP
        if (!ctx.exec.initializing_forces && !ctx.exec.trial_evaluation) {
            if (!ctx.exec.evaluation_transaction)
                throw std::logic_error(
                    "CUDA NDDO requires its parent's evaluation transaction");
            ctx.exec.evaluation_transaction->enlist(*this);
            workspace_->stage(static_cast<cudaStream_t>(ctx.stream));
        }
#endif
        return iterations;
    } catch (...) {
        discard_evaluation();
        // Drain pending work without replacing the original solve failure.
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream));
        throw;
    }
}
} // namespace ATV::cuda::semiempirical
