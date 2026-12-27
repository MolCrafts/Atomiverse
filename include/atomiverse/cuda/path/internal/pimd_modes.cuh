#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include <memory>
#include <vector>

namespace ATV::cuda::path::internal {

class PimdModes {
  public:
    PimdModes(const cpu::Frame& frame, int beads, double mass, double thermal,
              double spring, double trap, std::uint64_t seed);
    void advance(double time);
    double retrieve(cpu::Frame& frame);

    // Mode-major device rows, also used for prescribed-state impulse checks.
    double *q, *v;
    std::vector<TagInt> tags;

  private:
    std::unique_ptr<double, decltype(&cudaFree)> storage_{nullptr, cudaFree};
    int beads_, width_, count_;
    double* observation_;
    double* coefficients_;
    std::vector<double> host_;
    double mass_, spring_, trap_, interval_ = 0;
};
} // namespace ATV::cuda::path::internal
