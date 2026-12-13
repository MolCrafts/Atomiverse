#pragma once

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/frame/frame.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <memory>
#include <span>

namespace ATV::cuda::pw::internal {
class PeriodicD3 {
  public:
    PeriodicD3(const cpu::Frame&, ATV::pw::D3Damping, bool, cudaStream_t);
    ~PeriodicD3();
    void publish(cuda::Frame&, bool forces, bool stress, bool energy);
    std::span<const double> retrieve(bool forces, bool stress);

  private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};
} // namespace ATV::cuda::pw::internal
