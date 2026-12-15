/// @file cuda/planewave/internal/periodic_d3.cuh
/// @brief Device periodic PBE-D3, the CUDA twin of
///        `cpu::pw::internal::periodic_d3` (same kernels, core/planewave/
///        internal/d3.h; same translation orbits).
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <memory>
#include <span>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/frame/frame.cuh"

namespace ATV::cuda::pw::internal {

/// @brief Device D3 evaluator owned by one `cuda::pw::PW` across calls.
///
/// Buffers grow only when the atom count, the species set or an image grid
/// grows, so a fixed-shape trajectory allocates once. Each evaluation is
/// `enqueue` → optional `publish` → `wait`; `wait` must follow every
/// `enqueue`: it is where a coincident-atom fault is reported.
///
/// Device memory is O(N²/2 · S + T + N) for N atoms, S translations inside
/// the 40 Bohr coordination box and T pair translations; the constructor of
/// a too large problem throws instead of allocating.
class PeriodicD3 {
  public:
    PeriodicD3();
    ~PeriodicD3();
    PeriodicD3(const PeriodicD3&) = delete;
    PeriodicD3& operator=(const PeriodicD3&) = delete;

    /// @brief Enqueue one evaluation of `frame` on `stream` and stage its
    ///        result for the host (asynchronous copy into pinned memory).
    /// @param frame Atoms [Å], atomic numbers and the periodic cell.
    /// @param model Damping and the three-body switch.
    /// @param stream Stream that orders the evaluation, `publish` and `wait`.
    /// @throws std::invalid_argument for unsupported species or a cell
    ///         without volume; std::length_error when the buffers would
    ///         exceed the free device memory.
    void enqueue(const cpu::Frame& frame, const ATV::pw::D3& model,
                 cudaStream_t stream);

    /// @brief Add the enqueued term to a device frame (asynchronous).
    /// @param target Frame whose forces [eV/Å], energy [eV] and virial [eV]
    ///        receive the term.
    /// @param forces Add forces to `target.atoms.f*`.
    /// @param stress Add the virial to `target.scalars->stress`.
    /// @param energy Add the energy to `target.scalars->energy`.
    void publish(cuda::Frame& target, bool forces, bool stress, bool energy);

    /// @brief Wait for the staged copy of the last `enqueue`.
    /// @return Energy [Ha], six virial lanes [Ha] and 3N forces [Ha/Bohr].
    /// @throws std::invalid_argument when two atoms coincide.
    std::span<const double> wait();

  private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};

} // namespace ATV::cuda::pw::internal
