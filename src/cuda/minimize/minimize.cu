/// @file cuda/minimize/minimize.cu
/// @brief Bound outstanding optimization work independently of the run budget.
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include <condition_variable>
#include <exception>
#include <mutex>

namespace ATV::cuda::minimizer {
namespace {
using internal::State;

// One pinned slot. Only the stream callback consumes its completed prefix.
// It calls no CUDA APIs and also releases the slot on asynchronous errors.
class BatchCapture final : public Component {
    internal::Batch& batch_;
    std::mutex mutex_;
    std::condition_variable available_;
    bool pending_ = false;
    cudaError_t status_ = cudaSuccess;
    std::exception_ptr failure_;

    static void publish(cudaStream_t, cudaError_t status, void* data) noexcept {
        auto& self = *static_cast<BatchCapture*>(data);
        auto& batch = self.batch_;
        std::lock_guard lock(self.mutex_);
        self.status_ = status;
        if (status == cudaSuccess && batch.trace) {
            try {
                auto& trace = *batch.trace;
                const auto count =
                    batch.host->completed - static_cast<BigInt>(trace.size());
                trace.insert(trace.end(), batch.host->records,
                             batch.host->records + count);
            } catch (...) {
                self.failure_ = std::current_exception();
            }
        }
        self.pending_ = false;
        self.available_.notify_one();
    }

  public:
    explicit BatchCapture(internal::Batch& batch) : batch_(batch) {}
    std::string name() const override { return "minimizer_trace"; }

    void launch(const LaunchContext& ctx) override {
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        pending_ = true;
        ATV_CUDA_CHECK(cudaMemcpyAsync(batch_.host, batch_.device,
                                       sizeof(State), cudaMemcpyDeviceToHost,
                                       stream));
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipStreamAddCallback(stream, publish, this, 0));
#else
        ATV_CUDA_CHECK(cudaStreamAddCallback(stream, publish, this, 0));
#endif
    }

    void before_launch(const LaunchContext&) override {
        std::unique_lock lock(mutex_);
        available_.wait(lock, [this] { return !pending_; });
        ATV_CUDA_CHECK(status_);
        if (failure_)
            std::rethrow_exception(failure_);
    }
};

__global__ void decide(State* state, const Verdict* votes, const bool* required,
                       std::size_t count, const ForceFault* fault) {
    if (!state->enabled)
        return;
    driver::internal::DeviceVerdict decision;
    for (std::size_t i = 0; i < count; ++i)
        decision.add(i, votes[i], required[i]);
    if (fault && fault->kinds) {
        state->fault = *fault;
        decision.stopped = true;
    }
    ++state->completed;
    state->decision = decision;
    state->enabled = decision.result() == Verdict::Continue;
}
} // namespace

internal::Batch::~Batch() {
    cudaFree(device);
    cudaFreeHost(host);
    cudaFree(votes);
    cudaFree(requirements);
}

BigInt Minimize::run(cpu::Frame& frame, BigInt max_iter) {
    if (max_iter < 0)
        throw std::invalid_argument(
            "Minimize iteration budget must be nonnegative");
    const auto mobile = cpu::minimizer::internal::mobile_count(frame, false);
    // Keep the immutable mask alive through graph destruction, including
    // partial teardown on failure. No mask storage for unselected runs.
    std::unique_ptr<int, decltype(&cudaFree)> mask(nullptr, cudaFree);
    internal::Batch batch;
    BatchCapture capture(batch);
    try {
        setup_pass(frame);
        auto& opt = this->backend_->context().opt;
        if (mobile && *mobile != frame.nlocal()) {
            const auto bytes = frame.nlocal() * sizeof(int);
            int* device = nullptr;
            ATV_CUDA_CHECK(device_malloc(&device, bytes));
            mask.reset(device);
            ATV_CUDA_CHECK(cudaMemcpy(
                device, frame.span(ATV::minimizer::kAtomFixed).data(), bytes,
                cudaMemcpyHostToDevice));
        }
        opt.fixed = mask.get();
        opt.mobile = mobile.value_or(frame.nlocal());
        auto& context = backend_->context();
        const auto stream = static_cast<cudaStream_t>(context.stream);
        std::vector<Criterion::DevicePolicy> policies;
        bool bounded = max_iter > 0;
        // An unknown component may have host side effects or a kernel
        // without a phase predicate. Preserve its exact launch count.
        for_each_pending([&](const Component& component) {
            const auto& t = typeid(component);
            if (t != typeid(ZeroForces) && t != typeid(ZeroEnergy)
                && t != typeid(ZeroStress) && t != typeid(BondHarmonic)
                && t != typeid(PairLJCut) && t != typeid(NeighborList)
                && t != typeid(CG) && t != typeid(FIRE) && t != typeid(LBFGS)
                && t != typeid(SteepestDescent)
                && !dynamic_cast<const internal::PredicatedForce*>(&component)
                && !dynamic_cast<const Criterion*>(&component)
                && !dynamic_cast<const AsyncConsumer*>(&component))
                bounded = false;
        });
        {
            DispatchGuard guard{*this};
            for (auto* criterion : criteria_) {
                policies.push_back(criterion->device_policy());
                bounded &= bool(policies.back());
            }
        }
        if (bounded) {
            const auto count = criteria_.size();
            auto required = std::make_unique<bool[]>(count);
            for (std::size_t i = 0; i < count; ++i)
                required[i] = criteria_[i]->contributes_to_convergence();
            ATV_CUDA_CHECK(device_malloc(&batch.device, sizeof(State)));
            ATV_CUDA_CHECK(cudaMallocHost(&batch.host, sizeof(State)));
            ATV_CUDA_CHECK(
                device_malloc(&batch.votes, count * sizeof(Verdict)));
            ATV_CUDA_CHECK(
                device_malloc(&batch.requirements, count * sizeof(bool)));
            *batch.host = State{};
            ATV_CUDA_CHECK(cudaMemcpy(batch.device, batch.host, sizeof(State),
                                      cudaMemcpyHostToDevice));
            ATV_CUDA_CHECK(cudaMemcpy(batch.requirements, required.get(),
                                      count * sizeof(bool),
                                      cudaMemcpyHostToDevice));
            opt.batch = &batch;
            opt.enabled = &batch.device->enabled;
        }
        this->backend_->prepare_run();
        // Enqueue only: the caller (the L-BFGS line search) judges the
        // trial on the device, the force fault included.
        this->backend_->context().opt.reeval_forces = [this](bool) {
            const int phase = slot_of(ATV::minimizer::Phase::force);
            this->backend_->execute_phases(0, phase, phase + 1);
        };
        // LAMMPS src/min.cpp Min::setup → Output::setup, e8c4c278a8
        // (Copyright (2003) Sandia Corporation, GPL-2.0-only): the
        // initial state is written as step 0; iteration s ends at
        // completed iteration s + 1 (`++update->ntimestep`). The
        // budget's last iteration is `update->laststep`: thermo prints
        // it whatever the cadence (`samples_final_step`).
        this->backend_->setup_output(0);
        this->backend_->set_report_step(max_iter - 1);
        BigInt iters = 0;
        bool stopped = false;
        if (!bounded) {
            for (BigInt s = 0; s < max_iter; ++s) {
                this->mutable_outer_status().reset();
                step_once(s);
                ++iters;
                if (this->poll_criteria_(s) != Verdict::Continue) {
                    stopped = true;
                    break;
                }
            }
        } else {
            DispatchGuard guard{*this};
            while (iters < max_iter) {
                const BigInt end =
                    iters + std::min<BigInt>(State::capacity, max_iter - iters);
                for (BigInt s = iters; s < end; ++s) {
                    step_once(s);
                    for (std::size_t i = 0; i < policies.size(); ++i)
                        policies[i](&batch.device->metrics, s, opt.enabled,
                                    batch.votes + i, context.stream);
                    decide<<<1, 1, 0, stream>>>(
                        batch.device, batch.votes, batch.requirements,
                        policies.size(), backend_->frame().force_fault);
                }
                const LaunchContext boundary{
                    context, backend_->frame(),
                    slot_of(ATV::minimizer::Phase::end_of_step), end - 1};
                capture.launch(boundary);
                // Admission of the next chunk needs the sole capture slot.
                capture.before_launch(boundary);
                const auto& result = *batch.host;
                if (result.failure)
                    internal::throw_line_failure(result.failure,
                                                 backend_->frame());
                if (result.decision.invalid)
                    throw std::logic_error(
                        "Criterion returned Converged without declaring "
                        "contributes_to_convergence()");
                iters = result.completed;
                metrics_ = result.metrics;
                batch.check->last_energy_ = metrics_.energy;
                batch.check->max_force_ = metrics_.max_force;
                if (!result.enabled) {
                    if (result.fault.kinds)
                        cuda::throw_if_force_fault(backend_->frame());
                    const auto verdict = result.decision.result();
                    status_.converged = verdict == Verdict::Converged;
                    status_.stop_requested = verdict == Verdict::Stop;
                    status_.reason =
                        criteria_.at(result.decision.reason)->name();
                    stopped = true;
                    break;
                }
            }
            opt.enabled = nullptr;

            if (stopped && context.capture)
                context.capture->drain(true);
        }
        this->backend_->set_report_step(-1);
        // LAMMPS Min::run: a stop before MAXITER forces output of the
        // final state (dumps and thermo, each unless already written).
        // The verdict is host-side already; this enqueues device work
        // and reads nothing back.
        if (stopped)
            this->backend_->final_output(iters);
        opt.batch = nullptr;
        teardown_pass(frame);
        return iters;
    } catch (...) {
        // The backend ledger owns partial builds and reverse destruction.
        if (this->backend_) {
            try {
                this->backend_->shutdown();
            } catch (...) {
            }
        }
        this->built_plugins_.clear();
        throw;
    }
}

} // namespace ATV::cuda::minimizer
