#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/device/compat/cuda/std/array.h"

namespace ATV::cuda::md::internal {
using Moment = ::cuda::std::array<double, 3>;
struct PolarizationResult {
    double mu[3], p[3];
    double ez, reported_ez, energy;
};

// Prepared force per charge and conversion back to the public field unit.
struct Displacement {
    double x, y, z, scale, four_pi_k;
    bool feedback;
};

// Each component samples independently at its own phase.
class Polarization {
  public:
    void prepare(const BuildContext& ctx, bool require_volume);
    void reduce(const LaunchContext& ctx, const Displacement* field = nullptr);
    void retrieve();
    void release();

    PolarizationResult host{};
    PolarizationResult* device = nullptr;

  private:
    Moment* partials_ = nullptr;
    int blocks_ = 0;
};
} // namespace ATV::cuda::md::internal
