#pragma once

#include "atomiverse/core/mat3.h"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/electronic/london_d2.h"
#include <span>

namespace ATV::cuda::pw::internal {

struct LondonTerm {
    double energy_ha;
    double virial_ha[6];
    double force_au[3];
};

class LondonSum {
  public:
    LondonSum(const electronic::LondonD2& model, const Mat3& cell_bohr,
              std::span<const std::size_t> species, const Frame& frame,
              cudaStream_t stream);
    ~LondonSum();
    LondonSum(const LondonSum&) = delete;
    LondonSum& operator=(const LondonSum&) = delete;
    const LondonTerm* retrieve(bool all_forces);
    void publish(Frame& target, bool forces, bool scalars, bool stress) const;

  private:
    cudaStream_t stream_;
    int count_;
    LondonTerm* device_ = nullptr;
    LondonTerm* host_ = nullptr;
    electronic::LondonD2::Pair* pairs_ = nullptr;
    std::size_t* species_ = nullptr;
    void release();
};

} // namespace ATV::cuda::pw::internal
