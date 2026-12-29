#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include <memory>
#include <type_traits>
#include <vector>

namespace ATV::cuda::path::internal
{

class PimdModes
{
  public:
    PimdModes(const cpu::Frame& frame, int beads, double mass, double thermal, double spring, double trap,
              std::uint64_t seed);
    [[nodiscard]] bool matches(const cpu::Frame& frame) const;
    void advance(double time);
    double retrieve(cpu::Frame& frame);

    // Mode-major device rows.
    [[nodiscard]] double* positions() const { return q_; }
    [[nodiscard]] double* velocities() const { return v_; }

  private:
    double *q_ = nullptr, *v_ = nullptr;
    std::vector<TagInt> tags;
    std::unique_ptr<double, decltype(&cudaFree)> storage_{nullptr, cudaFree};
    int beads_, width_, count_;
    double* observation_;
    double* coefficients_;
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> stream_{nullptr,
                                                                                               cudaStreamDestroy};
    std::unique_ptr<double, decltype(&cudaFreeHost)> host_{nullptr, cudaFreeHost};
    double* partials_;
    std::size_t scratch_bytes_ = 0;
    std::unique_ptr<void, decltype(&cudaFree)> scratch_{nullptr, cudaFree};
    double mass_, spring_, trap_, interval_ = 0;
};
} // namespace ATV::cuda::path::internal
