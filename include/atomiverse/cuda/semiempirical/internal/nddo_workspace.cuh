/// @file cuda/semiempirical/internal/nddo_workspace.cuh
/// @brief Method-owned NDDO storage and physical steps. No iteration runner.
#pragma once

#include <array>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cuda::semiempirical::internal {

/// Small convergence/error bundle; no electronic arrays cross the SCF boundary.
struct NddoMetrics {
    double energy = 0, previous_energy = 0, energy_delta = 0;
    double density_delta = 0, nuclear_energy = 0;
    int pair_error = 0, eigen_info = 0, identity_changed = 0;
    int iterations = 0;
    int rotations = 0;
    bool use_rotation = false, rotation_error = false;
    double rotation_delta = 0, previous_rotation = 0;
    Verdict verdict = Verdict::Continue;
    bool valid = false;
    int cap = 0;
    double dtol = 0, etol = 0;
    driver::internal::DeviceVerdict decision;
    ConvergenceMetrics values;
    Verdict vote = Verdict::Continue;
    int enabled = 1;
    bool external = false;

    __host__ __device__ void decide(int cap, double dtol, double etol) {
        ++iterations;
        valid = !pair_error && !eigen_info && std::isfinite(energy)
                && std::isfinite(density_delta)
                && (iterations == 1 ? energy_delta == HUGE_VAL
                                    : std::isfinite(energy_delta));
        if (!valid)
            verdict = Verdict::Stop;
        else if (density_delta <= dtol && energy_delta <= etol)
            verdict = Verdict::Converged;
        else
            verdict = iterations < cap ? Verdict::Continue : Verdict::Stop;
    }

    __host__ __device__ void publish(ConvergenceMetrics& values) const {
        values.energy = energy;
        values.energy_change = energy_delta;
        values.residual = density_delta;
    }
};

void check_solver(cusolverStatus_t status);
void check_blas(cublasStatus_t status);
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
    Verdict verdict(const cuda::LoopState& state) override;
    double density_tol = 1e-8, energy_tol = 1e-10;

  private:
    NddoWorkspace& work_;
};

/// Only persistent data, parameter preparation and physical single-step bodies.
/// AM1 / RM1 own their Driver plans, loops, budgets and publication decisions.
struct NddoWorkspace {
    explicit NddoWorkspace(ATV::semiempirical::SemiEmpiricalMethod method,
                           int charge = 0);
    ~NddoWorkspace();
    NddoWorkspace(const NddoWorkspace&) = delete;
    NddoWorkspace& operator=(const NddoWorkspace&) = delete;

    void ensure(const cuda::Frame& frame, cudaStream_t stream,
                bool trial_evaluation = false);
    void prepare(const cuda::Frame& frame, cudaStream_t stream, int cap);
    void diagonalize(cudaStream_t stream);
    void density(cudaStream_t stream);
    void fock(const cuda::Frame& frame, cudaStream_t stream,
              const double* projector = nullptr);
    void check(cudaStream_t stream);
    void compute_forces(const cuda::Frame& frame, cudaStream_t stream);
    void retrieve_metrics(const cuda::Context& ctx);
    void record_energy(double energy);
    void stage(cudaStream_t stream);
#ifndef ATV_GPU_HIP
    void setup_solver();
    void setup_observers(const Plan<cuda::Component>& plan, int cap);
    // Mapped check records outlive molecular identity changes. Only the
    // terminal retrieval makes them visible to the phase observers.
    NddoMetrics *checks = nullptr, *device_checks = nullptr;
    int check_capacity = 0;
    void setup(const cuda::Frame& frame, cudaStream_t stream,
               const Plan<cuda::Component>& plan, int cap,
               const std::vector<cuda::Criterion*>& criteria);
    void capture(const cuda::Frame& frame, cudaStream_t stream);
    void launch(const cuda::Context& ctx, const cuda::Frame& frame, int cap);
    struct Policy {
        Criterion::DevicePolicy enqueue;
        bool required;
        Criterion* criterion;
    };
    std::vector<Policy> policies;
    bool host_poll = false;
    std::mutex mutex;
    std::condition_variable completed;
    int outstanding = 0;
    bool terminal = false;
    void invalidate_graph() noexcept;
    cudaGraphExec_t graph = nullptr, response_graph = nullptr;
    void rotate(const cuda::Frame& frame, cudaStream_t stream,
                cudaGraphConditionalHandle loop);
    cusolverDnParams_t solver_params = nullptr;
    std::size_t eigen_bytes = 0;
    const void *x = nullptr, *y = nullptr, *z = nullptr;

#endif
    void commit() noexcept;
    void discard() noexcept { pending = false; }
    void publish(cuda::Frame& frame, cudaStream_t stream, bool accumulate);
    void download(cudaStream_t stream);
    void release(bool keep_observers = false) noexcept;

    ATV::semiempirical::NDDOResult result;
    std::array<NddoStep, 4> stages;
    NddoConverged criterion;
    const ATV::semiempirical::SemiEmpiricalMethod method;
    const int charge;
    bool accepted = false, results_on_host = false, forces_valid = false;
    bool pending = false;
    int n_atoms = 0, n = 0, occupied = 0;
    double sum_eisol = 0, sum_atomic_heat = 0;
    // Dense matrices: H, F, C, P, Pnext, Paccepted, Ppending, Pforce.
    double* matrices = nullptr;
    double *h = nullptr, *f = nullptr, *c = nullptr, *p = nullptr;
    double *next = nullptr, *accepted_p = nullptr, *eigenvalues = nullptr;
    double *pending_p = nullptr, *force_p = nullptr;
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
#ifdef ATV_GPU_HIP
    int eigen_work_size = 0;
#endif
};
} // namespace ATV::cuda::semiempirical::internal
