#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/termination.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <atomic>
#include <atomiverse/cuda/device/compat/cuda/atomic.h>

namespace ATV::cuda {
namespace {
__global__ void compose_k(Termination::Record* r, const ForceFault* fault,
                          int* slots, const int* requirements, int count,
                          int* published) {
    if (!live(r))
        return;
    int stop = r->stop_code;
    int success = 0;
    bool satisfied = true;
    int error = r->error_code;
    if (!error && fault && fault->kinds)
        error = Termination::force_fault;
    for (int i = 0; i < count; ++i) {
        const auto v = static_cast<Verdict>(slots[i]);
        if (v == Verdict::Stop && !stop)
            stop = i + 1;
        if (requirements[i]) {
            satisfied &= v == Verdict::Converged;
            if (!success)
                success = i + 1;
        } else if (v == Verdict::Converged && !error) {
            error = Termination::guard_converged;
        }
        slots[i] = static_cast<int>(Verdict::Continue);
    }
    ++r->iterations;
    r->stop_code = 0;
    if (error) {
        r->state = Termination::failed;
        r->code = error;
    } else if (stop) {
        r->state = Termination::stopped;
        r->code = stop;
    } else if (success && satisfied) {
        r->state = Termination::converged;
        r->code = success;
    } else {
        return;
    }
#ifdef ATV_GPU_HIP
    __hip_atomic_store(published, static_cast<int>(r->state), __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
#else
    ::cuda::atomic_ref<int, ::cuda::thread_scope_system>(*published)
        .store(r->state, ::cuda::memory_order_release);
#endif
}
} // namespace
Termination::Termination(const std::vector<Criterion*>& criteria)
    : count_(criteria.size()) {
    std::vector<int> requirements;
    for (auto* criterion : criteria) {
        requirements.push_back(criterion->contributes_to_convergence());
        reason(criterion->name());
    }
    try {
        ATV_CUDA_CHECK(cudaMalloc(&record_, sizeof(*record_)));
        ATV_CUDA_CHECK(cudaMalloc(&metrics_, sizeof(*metrics_)));
        if (count_) {
            ATV_CUDA_CHECK(cudaMalloc(&requirements_, count_ * sizeof(int)));
            ATV_CUDA_CHECK(cudaMalloc(&slots_, count_ * sizeof(int)));
            ATV_CUDA_CHECK(cudaMemcpy(requirements_, requirements.data(),
                                      count_ * sizeof(int),
                                      cudaMemcpyHostToDevice));
        }
        ATV_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_state_),
                                     sizeof(int),
                                     cudaHostAllocMapped
#ifdef ATV_GPU_HIP
                                         | hipHostMallocCoherent
#endif
                                     ));
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&device_state_), host_state_, 0));
    } catch (...) {
        release();
        throw;
    }
}

void Termination::release() noexcept {
    cudaFree(record_);
    cudaFree(metrics_);
    cudaFree(slots_);
    cudaFree(requirements_);
    if (host_state_)
        cudaFreeHost(host_state_);
}
Termination::~Termination() { release(); }

int Termination::reason(std::string message) {
    messages_.push_back(std::move(message));
    return static_cast<int>(messages_.size() - 1);
}
void Termination::arm(void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    std::atomic_ref<int>(*host_state_)
        .store(running, std::memory_order_release);
    ATV_CUDA_CHECK(cudaMemsetAsync(record_, 0, sizeof(*record_), s));
    ATV_CUDA_CHECK(cudaMemsetAsync(metrics_, 0, sizeof(*metrics_), s));
    if (count_)
        ATV_CUDA_CHECK(cudaMemsetAsync(slots_, 0, count_ * sizeof(int), s));
}
bool Termination::observed() const noexcept {
    return std::atomic_ref<int>(*host_state_).load(std::memory_order_acquire)
           != running;
}
void Termination::compose(const ForceFault* fault, void* stream) {
    compose_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        record_, fault, slots_, requirements_, count_, device_state_);
    ATV_CUDA_CHECK(cudaGetLastError());
}
Termination::Record Termination::read(ConvergenceMetrics& metrics) const {
    Record result;
    ATV_CUDA_CHECK(
        cudaMemcpy(&result, record_, sizeof(result), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&metrics, metrics_, sizeof(metrics),
                              cudaMemcpyDeviceToHost));
    return result;
}
} // namespace ATV::cuda
