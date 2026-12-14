/// @file cuda/driver/termination.cuh
/// @brief Engine-private state of a device-judged loop.
#pragma once
#include "atomiverse/core/verdict.h"
#include <string>
#include <vector>

namespace ATV::cuda {
struct ForceFault;
class Criterion;
class Termination {
  public:
    enum State { running, converged, stopped, failed };
    enum { force_fault = -1, guard_converged = -2 };
    struct Record {
        State state;
        int code;
        long long iterations;
        int stop_code;
        int error_code;
    };

    explicit Termination(const std::vector<Criterion*>& criteria);
    ~Termination();
    Termination(const Termination&) = delete;
    Termination& operator=(const Termination&) = delete;
    int reason(std::string name);
    int error(std::string message) { return reason(std::move(message)); }
    const std::string& message(int code) const { return messages_.at(code); }
    void arm(void* stream);
    bool observed() const noexcept;
    void compose(const ForceFault* fault, void* stream);
    Record read(ConvergenceMetrics& metrics) const;
    Record* record() const { return record_; }
    ConvergenceMetrics* metrics() const { return metrics_; }
    int* slot(int index) const { return slots_ + index; }

  private:
    void release() noexcept;
    Record* record_ = nullptr;
    ConvergenceMetrics* metrics_ = nullptr;
    int* slots_ = nullptr;
    int* requirements_ = nullptr;
    int* host_state_ = nullptr;
    int* device_state_ = nullptr;
    int count_ = 0;
    std::vector<std::string> messages_{""};
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ inline bool live(const Termination::Record* record) {
    return record->state == Termination::running;
}
__device__ inline void request_stop(Termination::Record* record, int code) {
    atomicCAS(&record->stop_code, 0, code);
}
__device__ inline void raise(Termination::Record* record, int code) {
    atomicCAS(&record->error_code, 0, code);
}
#endif
} // namespace ATV::cuda
