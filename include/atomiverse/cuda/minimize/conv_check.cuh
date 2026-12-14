/// @file cuda/minimize/conv_check.cuh
/// @brief Device reduction of force, displacement and energy-change metrics.
#pragma once
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV::cuda::minimizer {
/// @brief Optimizer-owned scratch for publishing one sample per live iteration.
class ConvCheck {
  public:
    /// @brief Allocate accumulators and reset the energy history.
    /// @param n_atoms Local atom count for RMS normalization.
    void build(int n_atoms);
    /// @brief Release the accumulators.
    void destroy();
    /// @brief Enqueue a reduction and publish its result to the active loop.
    /// @param ctx Launch context containing the termination record.
    /// @param x_prev Previous planar coordinates [run length units], or null.
    /// @param step Number of optimizer moves enqueued.
    void measure(const LaunchContext& ctx, const mixed_t* x_prev, BigInt step);

  private:
    int n_ = 0;
    acc_t* d_metrics_ = nullptr;
    int* has_sample_ = nullptr;
};
} // namespace ATV::cuda::minimizer
