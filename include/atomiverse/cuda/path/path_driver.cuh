#pragma once

#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda {

/// @brief Borrowed launch view. All arrays reside on device. Topology,
/// identity, atom counts, masses, charges and the cell are immutable.
struct ReplicaBand {
    Frame* frames;
    const double* parameters;
    std::int64_t* steps; ///< Per-image serializable Frame step.
    int* converged;      ///< Write 0 or 1 for each image on each evaluation.
    int size;
};

/// @brief Opt in to fixed graph replay on the entire band. Implementations
/// use runtime.replicas and runtime.device_step, never cached Frame pointers,
/// host iteration numbers, host stopping decisions or per-launch allocations.
struct BandOperation {};

template <>
struct PhaseTraits<ATV::path::Phase> {
    static constexpr auto eval_phase = path::Phase::force;
    static constexpr auto neighbor_phase = path::Phase::force;
    static constexpr auto end_phase = path::Phase::end_of_step;
};

/// @brief Evaluate independent harmonic images and advance a coupled band
/// until every image is satisfied or the iteration budget expires.
class PathDriver final : public Driver<path::Phase> {
  public:
    /// @brief Install per-image force, energy and virial clears.
    PathDriver();

    /// @brief Run the band and publish the selected geometry and metadata.
    /// @param frame Initial and result Frame in run units.
    /// @param expansion Linear interpolation or identity replication.
    /// @param max_iter Maximum number of band force evaluations.
    /// @return Completed evaluations.
    int run(cpu::Frame& frame, const cpu::ReplicaExpansion& expansion,
            int max_iter);

  private:
    void validate_components() const override;
};
} // namespace ATV::cuda
