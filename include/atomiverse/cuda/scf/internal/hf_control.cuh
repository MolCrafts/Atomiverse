/// @file cuda/scf/internal/hf_control.cuh
/// @brief Device acceptance and bounded submission of one HF solve.
#pragma once

#include "atomiverse/cuda/scf/internal/status_window.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda::scf::internal {

struct UhfBeta;

/// @brief Progress of one HF solve, written by the device only.
struct HfStatus {
    int polishing;  ///< This iteration confirms a converged one.
    int iterations; ///< Accepted iteration count, zero while unconverged.
    int failed;     ///< First eigensolver or guess error, zero without one.
    double energy;  ///< Energy of the accepted iteration [eV].
    bool ended() const { return iterations || failed; }
};

/// @brief Decides on the device when an RHF or UHF solve has converged.
///
/// A solve is accepted when an iteration meets the convergence criteria and
/// the next one, run with the bare Fock matrix (no DIIS, no level shift),
/// meets them again. The host may already have submitted later iterations, so
/// the accepted orbitals and densities are kept apart and copied back.
class HfControl {
  public:
    /// @param n AO count.
    /// @param spins One for RHF, two for UHF.
    /// @param stream Stream of every later call.
    HfControl(int n, int spins, cudaStream_t stream);

    /// @brief Clear the status before the first kernel that can report an
    ///        error of the next solve.
    void begin();

    /// @brief Device record; `failed` takes the first error of a solver.
    HfStatus* status() { return status_.data().get(); }

    /// @brief Advance the status from `ws.d_converged` after iteration `step`.
    /// @param energy Device energy of this iteration [eV].
    /// @param beta Beta orbitals and density of a UHF solve, else null.
    void accept(const SCFWorkspace& ws, const UhfBeta* beta,
                const double* energy, int step);

    /// @brief Submit iterations until the device has accepted or failed one.
    ///
    /// The host waits without a device synchronization, and at most two
    /// iterations run after the accepted one. The accepted C, eigenvalues, P
    /// and energy are back in place for every kernel launched after this
    /// call.
    /// @param cap Iteration limit.
    /// @param step Submits iteration `i`, ending with `accept`.
    /// @throws std::runtime_error when no iteration was accepted.
    template <class Step>
    HfStatus iterate(const SCFWorkspace& ws, const UhfBeta* beta,
                     double* energy, int cap, Step&& step) {
        window_.reopen();
        for (int i = 0; i < cap && window_.next(); ++i) {
            step(i);
            window_.publish(status());
        }
        return finish_(ws, beta, energy, cap);
    }

  private:
    HfStatus finish_(const SCFWorkspace& ws, const UhfBeta* beta,
                     double* energy, int cap);
    /// Accepted C, P and eigenvalues of one spin.
    double* snapshot_(int spin) {
        return snapshots_.data().get() + spin * (2 * n_ + 1) * n_;
    }

    int n_;
    cudaStream_t stream_;
    thrust::device_vector<HfStatus> status_;
    thrust::device_vector<double> snapshots_;
    StatusWindow<HfStatus> window_;
};

} // namespace ATV::cuda::scf::internal
