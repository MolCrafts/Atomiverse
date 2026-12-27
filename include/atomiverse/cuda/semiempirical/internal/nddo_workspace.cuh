/// @file cuda/semiempirical/internal/nddo_workspace.cuh
/// @brief Method-owned NDDO storage and physical steps. No iteration runner.
#pragma once

#include <array>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cstddef>
#include <vector>

#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cuda::semiempirical::internal {

/// Small convergence/error bundle; no electronic arrays cross the SCF boundary.
struct NddoMetrics {
    double energy = 0, previous_energy = 0, energy_delta = 0;
    double density_delta = 0, nuclear_energy = 0;
    // Independent primitive outputs. The criterion owns the convergence flag.
    double trial_delta, spectral_bound[2];
    int spin_info[2], failed, converged;
    int core_error = 0, pair_error = 0, eigen_info = 0, identity_changed = 0;
    int iterations = 0;
};

void check_solver(cusolverStatus_t status);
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
    void judge_spins(cudaStream_t stream) const;
    Verdict verdict(const cuda::LoopState& state) override;
    double density_tol = 1e-8, energy_tol = 1e-10;

  private:
    NddoWorkspace& work_;
};

/// Only persistent data, parameter preparation and physical single-step bodies.
/// AM1 / RM1 own their Driver plans, loops, budgets and publication decisions.
struct NddoWorkspace {
    // Larger batches can trigger host norm reads inside cuSOLVER.
    static constexpr int kMaxUhfOrbitals = 32;

    explicit NddoWorkspace(ATV::semiempirical::SemiEmpiricalMethod method,
                           int charge = 0);
    ~NddoWorkspace();
    NddoWorkspace(const NddoWorkspace&) = delete;
    NddoWorkspace& operator=(const NddoWorkspace&) = delete;

    void ensure(const cuda::Frame& frame, cudaStream_t stream,
                bool trial_evaluation = false);
    void prepare(const cuda::Frame& frame, cudaStream_t stream);
    void diagonalize(cudaStream_t stream);
    void form_spin_projectors(cudaStream_t stream);
    void density(cudaStream_t stream);
    void fock(const cuda::Frame& frame, cudaStream_t stream);
    void check(cudaStream_t stream);
    void compute_forces(const cuda::Frame& frame, cudaStream_t stream);
    void record_energy(double energy);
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
    const int charge;
    bool projectors_ready = false;
    bool accepted = false, results_on_host = false, forces_valid = false;
    bool pending = false;
    int unpaired = 0, beta_occupied = 0;
#ifdef ATV_GPU_HIP
    syevjInfo_t jacobi = nullptr;
#else
    cudaGraphExec_t closed_exec = nullptr;
    cudaStream_t captured_stream = nullptr;
    int captured_cap = 0;
    double captured_density = 0, captured_energy = 0;
    cusolverDnParams_t spin_params = nullptr;
    std::size_t spin_bytes = 0;
#endif
    double* spin_history = nullptr;
    double* host_output = nullptr;
    int n_atoms = 0, n = 0, occupied = 0;
    double sum_eisol = 0, sum_atomic_heat = 0;
    // UHF doubles F/C/next and keeps total, alpha, beta together in
    // each current, accepted and pending density allocation.
    double* matrices = nullptr;
    double* pair_tiles = nullptr; // Geometry cache stored in matrices.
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
    double* eigen_work = nullptr;
    int eigen_work_size = 0;
};
} // namespace ATV::cuda::semiempirical::internal
