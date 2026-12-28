/// @file cuda/minimize/conv_check.cuh
/// @brief ConvCheck — the shared convergence-METRIC reduction for the CUDA Optimizer
///        components (`SteepestDescent` / `CG` / `LBFGS`).
///
/// **It measures. It does not decide.** It used to do both: it carried the five
/// tolerances and wrote `outer_status.converged = true` itself. So the criteria could
/// not be changed without touching the algorithm, and — the part that shipped as a bug
/// on the CPU twice — an inner loop's convergence stopped the loop above it.
///
/// The device reduces and normalizes the metrics and retains the previous
/// energy. Host criteria still require a pinned record and a stream wait per
/// measurement. A host trace may discard samples without losing energy history.
///
/// @see cuda/driver/criterion.cuh for the handler that judges these metrics
/// @see cpu/minimizer/lbfgs.cpp for the CPU publish-don't-decide sibling
#pragma once

#include <vector>

#include "atomiverse/core/optimization_record.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV
{
namespace cuda
{
namespace minimizer
{

/// @brief Fused force/displacement metric reduction, published to the loop.
///
/// Lifecycle mirrors the owning component: `build()` allocates the
/// device accumulators + pinned host mirror, `measure()` runs once per
/// `convergence_check` phase, `destroy()` releases.
///
/// Copyable only before `build()` (raw device pointers; components are
/// copied into the Plan at registration time, before any allocation).
class ConvCheck
{
  public:
    /// @brief Allocate device metric accumulators + pinned host mirror.
    /// @param n_atoms Atom count (fixes the RMS normalizations).
    void build(int n_atoms);

    /// @brief Release all resources allocated in build().
    void destroy();

    /// @brief Publish metrics to the active batch or the synchronous host policy.
    ///
    /// The first sample has energy change 1e30. Later samples use the
    /// previous device record, even when the optimizer truncates its trace.
    ///
    /// @param ctx     Launch context (frame, stream, loop services).
    /// @param x_prev  Pre-step reconstructed positions [Angstrom], planar
    ///                [x:0..n, y:n..2n, z:2n..3n] mixed_t device buffer (saved
    ///                by the optimizer's search_direction step). Pass
    ///                `nullptr` when the optimizer keeps no previous geometry
    ///                (`SteepestDescent`) — the displacement metrics are then simply
    ///                not measured, and the handler is told so. May be stale at
    ///                step 0 — it is not read then.
    /// @param step    Optimizer step counter (post search_direction increment,
    ///                mirroring the CPU components).
    /// @param trace   Per-step diagnostics sink (host).
    void measure(const LaunchContext& ctx, const mixed_t* x_prev, BigInt step,
                 std::vector<ATV::minimizer::OptRecord>& trace);

    /// @brief Potential energy read back by the most recent measure() [eV].
    double last_energy() const { return last_energy_; }

    /// @brief Max force magnitude from the most recent measure() [eV/Angstrom].
    double max_force() const { return max_force_; }

  private:
    friend class Minimize;
    friend class InternalCoordinates;
    // Publish the latest sample without retaining a trajectory.
    void publish(const LaunchContext& ctx, const mixed_t* x_prev, BigInt step);

    bool image_aligned_ = false; ///< Previous positions already shifted by image counters.
    int n_ = 0;                  ///< Atom count.
    acc_t* d_metrics_ = nullptr; ///< Device {max_f, sum_f2, max_disp, sum_d2}.
    ATV::minimizer::OptRecord* d_record_ = nullptr;
    ATV::minimizer::OptRecord* h_record_ = nullptr;
    bool first_ = true;
    double last_energy_ = 0; ///< Energy at the latest measure [eV].
    double max_force_ = 0;   ///< Max |F| at the latest measure [eV/Angstrom].
};

} // namespace minimizer
} // namespace cuda
} // namespace ATV
