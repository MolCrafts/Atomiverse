/// @file cuda/semiempirical/internal/nddo_workspace.cuh
/// @brief Method-owned NDDO storage and physical steps. No iteration runner.
#pragma once

#include <array>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cuda::semiempirical::internal {

/// Small convergence/error bundle; no electronic arrays cross the SCF boundary.
struct NddoMetrics {
    double energy = 0, previous_energy = 0, energy_delta = 0;
    double density_delta = 0, nuclear_energy = 0;
    double density_tol = 0, energy_tol = 0; ///< This solve's controls.
    int pair_error = 0, eigen_info = 0, identity_changed = 0;
};

/// Largest AO count the captured eigen solve handles: cuSOLVER's
/// `cusolverDnXsyevBatched` (batch 1) is stream-capturable up to n = 512 and
/// fails capture above (measured: CUDA 13.0, cuSOLVER 12.0.4, RTX 5090),
/// while `cusolverDnDsyevd` synchronizes internally at every size.
inline constexpr int kDeviceEigenOrderLimit = 512;

std::size_t density_residual_workspace_bytes(int n);
/// Maximum absolute full-matrix density change. Nonfinite input yields infinity.
void density_residual(int n, const double* current, const double* next,
                      double* result, void* scratch, std::size_t bytes,
                      cudaStream_t stream);

struct NddoWorkspace;

class NddoStep final : public cuda::Component {
  public:
    bool supports_input_changes(InputChange) const override { return true; }
    NddoStep(NddoWorkspace& work, ATV::nddo::Phase phase)
        : work_(work), phase_(phase) {}
    std::string name() const override;
    void launch(const cuda::LaunchContext& ctx) override;
    /// The SCF iteration is replayed by the device loop's WHILE graph.
    bool graph_capturable() const override { return true; }
    /// Changes when the workspace reallocates (pointers baked in the graph).
    std::uint64_t graph_epoch() const override;

  private:
    NddoWorkspace& work_;
    ATV::nddo::Phase phase_;
};

class NddoConverged final : public cuda::Criterion {
  public:
    bool supports_input_changes(InputChange) const override { return true; }
    explicit NddoConverged(NddoWorkspace& work) : work_(work) {}
    std::string name() const override { return "nddo_converged"; }
    bool contributes_to_convergence() const override { return true; }
    /// The NDDO SCF is device-decided only (`run_device_loop_`).
    /// @throws std::logic_error Always.
    Verdict verdict(const cuda::LoopState& state) override;
    bool judges_on_device() const override { return true; }
    /// Converged when the density and energy residuals of the device metrics
    /// are inside tolerance; Stop on a pair, eigen or nonfinite failure.
    void enqueue_verdict(const cuda::LaunchContext& ctx, int* vote) override;
    void enqueue_retrieve(const cuda::Context& ctx) override;
    /// Publishes iterations, energies and loop metrics of the last iteration.
    void conclude(const cuda::LoopState& state) override;
    double density_tol = 1e-8, energy_tol = 1e-10;

  private:
    NddoWorkspace& work_;
};

/// Only persistent data, parameter preparation and physical single-step bodies.
/// AM1 / RM1 own their Driver plans, loops, budgets and publication decisions.
struct NddoWorkspace {
    explicit NddoWorkspace(ATV::semiempirical::SemiEmpiricalMethod method);
    ~NddoWorkspace();
    NddoWorkspace(const NddoWorkspace&) = delete;
    NddoWorkspace& operator=(const NddoWorkspace&) = delete;

    void ensure(const cuda::Frame& frame, cudaStream_t stream,
                bool trial_evaluation = false);
    void prepare(const cuda::Frame& frame, cudaStream_t stream);
    void diagonalize(cudaStream_t stream);
    void density(cudaStream_t stream);
    void fock(const cuda::Frame& frame, cudaStream_t stream);
    void check(cudaStream_t stream);
    void compute_forces(const cuda::Frame& frame, cudaStream_t stream);
    /// Copy the solved density into the pending buffer (device copy on
    /// @p stream: `p` keeps its address, which the SCF loop graph bakes).
    void stage(cudaStream_t stream);
    void commit() noexcept;
    void discard() noexcept { pending = false; }
    void publish(cuda::Frame& frame, cudaStream_t stream, bool accumulate);
    void download(cudaStream_t stream);
    void release() noexcept;

    ATV::semiempirical::NDDOResult result;
    std::array<NddoStep, 4> stages;
    NddoConverged criterion;
    const ATV::semiempirical::SemiEmpiricalMethod method;
    bool accepted = false, results_on_host = false, forces_valid = false;
    bool pending = false;
    int n_atoms = 0, n = 0, occupied = 0;
    double sum_eisol = 0, sum_atomic_heat = 0;
    // Seven dense matrices: H, F, C, P, Pnext, Paccepted, Ppending.
    double* matrices = nullptr;
    double *h = nullptr, *f = nullptr, *c = nullptr, *p = nullptr;
    double *next = nullptr, *accepted_p = nullptr, *eigenvalues = nullptr;
    double* pending_p = nullptr;
    double* charges = nullptr;
    double* forces =
        nullptr; // Interleaved 3*N FP64 force scratch, eV/Angstrom.
    NDDOAtom* atoms = nullptr;
    NddoMetrics *metrics = nullptr, *host_metrics = nullptr;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    void* eigen_params = nullptr; ///< `cusolverDnParams_t` (CUDA only).
    void* eigen_work = nullptr;
    std::size_t eigen_work_bytes = 0;
    std::vector<unsigned char> eigen_host_work;
    /// Bumps at every reallocation; keys the captured SCF loop graph.
    std::uint64_t generation = 0;
};
} // namespace ATV::cuda::semiempirical::internal
