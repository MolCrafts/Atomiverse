/// @file cuda/gpw/internal/periodic_d2.cuh
#pragma once

#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <memory>

namespace ATV::cuda::gpw::internal {

/// @brief One standalone geometry. Construction stages the image tiles and
/// enqueues D2 on the solver stream. Retrieve after SCF at the host boundary.
class PeriodicD2 {
  public:
    PeriodicD2(const cpu::Frame& frame, const ATV::pw::D2& model,
               cudaStream_t stream);
    ~PeriodicD2();
    cpu::pw::internal::DispersionTerm retrieve() const;

  private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};
} // namespace ATV::cuda::gpw::internal
