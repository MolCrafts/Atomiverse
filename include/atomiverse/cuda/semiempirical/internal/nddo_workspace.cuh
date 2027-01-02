/// @file cuda/semiempirical/internal/nddo_workspace.cuh
/// @brief Method-owned NDDO storage and physical steps. Shared graph execution for `NddoMethod`.
#pragma once

#include "atomiverse/cuda/device/event_ring.cuh"
#include <array>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/linalg/batched_eigen.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_rows.cuh"
#include "atomiverse/cuda/semiempirical/nddo_method.cuh"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cuda::semiempirical::internal
{

/// Small convergence/error bundle; no electronic arrays cross the SCF boundary.
struct NddoMetrics
{
    double energy = 0, previous_energy = 0, energy_delta = 0;
    double density_delta = 0, nuclear_energy = 0;
    // Independent primitive outputs. The criterion owns the convergence flag.
    double dipole_debye[3]{};
    double trial_delta = 0, spectral_bound[2]{};
    int spin_info[2]{}, failed = 0, converged = 0;
    int pair_error = 0, eigen_info = 0, identity_changed = 0;
    int iterations = 0;
    bool ion_retry = false;    // An ion waits for the orbitals of the eigensolver.
    bool levels_ready = false; // The response has resolved the spectrum of an ion.
    int rotations = 0;
    bool basis_ready = false;
    int full_solves = 0, refinement_steps = 0;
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
    bool external = false, core_error = false, neighbor_error = false;

    __host__ __device__ void measure()
    {
        ++iterations;
        valid = (pair_error == 0) && (eigen_info == 0) && std::isfinite(energy) && std::isfinite(density_delta) &&
                (iterations == 1 ? energy_delta == HUGE_VAL : std::isfinite(energy_delta));
    }

    __host__ __device__ void publish(ConvergenceMetrics& values) const
    {
        values.energy = energy;
        values.energy_change = energy_delta;
        values.residual = density_delta;
    }
};

std::size_t density_residual_workspace_bytes(int n);
/// Maximum absolute full-matrix density change. Nonfinite input yields infinity.
void density_residual(int n, const double* current, const double* next, double* result, void* scratch,
                      std::size_t bytes, cudaStream_t stream);

struct NddoWorkspace;
struct IonSystem;

class NddoStep final : public cuda::Component
{
  public:
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    NddoStep(NddoWorkspace& work, ATV::nddo::Phase phase) : work_(work), phase_(phase) {}
    [[nodiscard]] std::string name() const override;
    void launch(const cuda::LaunchContext& ctx) override;

  private:
    NddoWorkspace& work_;
    ATV::nddo::Phase phase_;
};

class NddoConverged final : public cuda::Criterion
{
  public:
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    explicit NddoConverged(NddoWorkspace& work) : work_(work) {}
    [[nodiscard]] std::string name() const override { return "nddo_converged"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    void judge_spins(cudaStream_t stream) const;
    Verdict verdict(const cuda::LoopState& state) override;
    // Fused into the graph decision so a device WHILE needs no host index.
    __host__ __device__ static Verdict judge(double density_delta, double energy_delta, double dtol, double etol)
    {
        return density_delta <= dtol && energy_delta <= etol ? Verdict::Converged : Verdict::Continue;
    }
    /// @param density Largest accepted density change (dimensionless).
    /// @param energy Largest accepted energy change [eV].
    void set_tolerances(double density, double energy)
    {
        density_tol_ = density;
        energy_tol_ = energy;
    }
    [[nodiscard]] double density_tol() const { return density_tol_; }
    [[nodiscard]] double energy_tol() const { return energy_tol_; }

  private:
    NddoWorkspace& work_;
    double density_tol_ = 1e-8, energy_tol_ = 1e-10;
};

// The graph owns fault precedence and the iteration budget.
__host__ __device__ inline void begin_vote(NddoMetrics& m)
{
    m.measure();
    m.decision = {};
    m.verdict = m.valid ? NddoConverged::judge(m.density_delta, m.energy_delta, m.dtol, m.etol) : Verdict::Stop;
    if (m.verdict == Verdict::Continue && m.iterations >= m.cap)
        m.verdict = Verdict::Stop;
    m.decision.add(0, m.verdict, true);
}

// The physical energy of the current density is in m.energy, without the nuclei.
__host__ __device__ inline void measure_energy(NddoMetrics& m)
{
    m.energy += m.nuclear_energy;
    m.energy_delta = std::fabs(m.energy - m.previous_energy);
    // This update changes no judgement: the first residual is infinity, as CPU.
    m.previous_energy = m.energy;
}

// Another iteration follows when the vote is open and no policy adds to it.
__host__ __device__ inline bool vote_iteration(NddoMetrics& m, NddoMetrics* checks)
{
    begin_vote(m);
    if (m.external)
    {
        m.values = {};
        m.publish(m.values);
    }
    if (checks)
        checks[m.iterations - 1] = m;
    return !m.external && m.verdict == Verdict::Continue;
}

// Storage and the graph nodes bound to its addresses travel together.
// Stages, criteria, transaction flags and host results stay with their owner.
struct NddoStorage
{
    int beta_occupied = 0;
    double* spin_history = nullptr;
    double* host_output = nullptr;
    int n_atoms = 0, n = 0, occupied = 0;
    bool ion = false; // A restricted standalone molecule with a net charge.
    double sum_eisol = 0, sum_atomic_heat = 0;
    // UHF doubles F/C/next and keeps total, alpha, beta together in
    // each current, accepted and pending density allocation.
    double* matrices = nullptr;
    NddoRows rows;
    NddoNeighbors standalone_neighbors;
    double* pair_tiles = nullptr;                       // Fixed throughout SCF and response at one geometry.
    double *accepted_c = nullptr, *pending_c = nullptr; // Paired with the matching density.
    double *h = nullptr, *f = nullptr, *c = nullptr, *p = nullptr;
    double *next = nullptr, *accepted_p = nullptr, *eigenvalues = nullptr;
    double *pending_p = nullptr, *force_p = nullptr;
    double* charges = nullptr;
    double* forces = nullptr; // Interleaved 3*N FP64 force scratch, eV/Angstrom.
    NDDOAtom* atoms = nullptr;
    NddoMetrics *metrics = nullptr, *host_metrics = nullptr;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    double* eigen_work = nullptr;
    cudaGraphExec_t graph = nullptr, response_graph = nullptr;
    std::unique_ptr<linalg::BatchedEigen> batched = std::make_unique<linalg::BatchedEigen>();
    syevjInfo_t pivot_params = nullptr;
    int start_work_size = 0; // Of the single precision start of an ion [floats].
    std::size_t eigen_bytes = 0;
    const void *x = nullptr, *y = nullptr, *z = nullptr;
};

/// Only persistent data, parameter preparation and physical single-step bodies.
/// `NddoMethod` owns the Driver plan, loop, budget and publication decision.
struct NddoWorkspace : NddoStorage
{
    // Larger batches can trigger host norm reads inside cuSOLVER.
    static constexpr int kMaxUhfOrbitals = 32;
    static constexpr int kRefinementLimit = 512;

    explicit NddoWorkspace(ATV::semiempirical::SemiEmpiricalMethod identity, int q = 0);
    ~NddoWorkspace();
    NddoWorkspace(const NddoWorkspace&) = delete;
    NddoWorkspace& operator=(const NddoWorkspace&) = delete;

    void ensure(const cuda::Frame& frame, cudaStream_t stream, bool trial_evaluation = false, bool standalone = false);
    void prepare(const cuda::Frame& frame, const cuda::Context& ctx, int cap);
    void diagonalize(cudaStream_t stream);
    void form_spin_projectors(cudaStream_t stream);
    void density(cudaStream_t stream);
    void fock(const cuda::Frame& frame, cudaStream_t stream, const double* projector = nullptr);
    void check(cudaStream_t stream) const;
    void compute_forces(const cuda::Frame& frame, cudaStream_t stream);
    void retrieve_metrics(const cuda::Context& ctx) const;
    void record_energy(double energy);
    void stage(cudaStream_t stream);
    void setup_solver();
    void diagonalize_restricted(cudaStream_t stream);
    void refine_basis(cudaStream_t stream);
    void start_ion(cudaStream_t stream);
    void iterate_ion(cudaStream_t stream, cudaGraphConditionalHandle loop);
    [[nodiscard]] IonSystem ion_system(double* mixed);
    [[nodiscard]] bool uses_refinement() const
    {
        return unpaired == 0 && !ion && occupied > 0 && occupied < n && n <= kRefinementLimit;
    }
    void setup_observers(const Plan<cuda::Component>& plan, int cap);
    // A completed submission exposes its mapped record to Check components.
    NddoMetrics *checks = nullptr, *device_checks = nullptr;
    int check_capacity = 0;
    void setup(const cuda::Frame& frame, cudaStream_t stream, const Plan<cuda::Component>& plan, int cap,
               const std::vector<cuda::Criterion*>& criteria);
    void capture(const cuda::Frame& frame, cudaStream_t stream);
    bool awaiting_retrieval = false;
    void launch(cuda::Context& ctx, cuda::Frame& frame, int cap);
    std::vector<Operation<cuda::Component>> observers;
    cuda::Frame observed_frame{};
    std::exception_ptr observer_error;
    void finish(NddoMethod& method, cuda::Context& ctx, bool publish_energy)
    {
        retrieve_metrics(ctx);
        awaiting_retrieval = false;
        if (host_metrics->neighbor_error)
            throw std::runtime_error("CUDA NDDO needs complete NeighborList rows without exclusions");
        if (observer_error)
            std::rethrow_exception(std::exchange(observer_error, {}));
        result.iterations = host_metrics->iterations;
        host_metrics->publish(method.metrics_);
        if (publish_energy && host_metrics->valid)
            record_energy(host_metrics->energy);
        method.publish_verdict_(host_metrics->decision);
    }
    void retrieve(NddoMethod& method, cuda::Context& ctx, bool accepted_by_parent)
    {
        if (!awaiting_retrieval)
            return;
        if (accepted_by_parent)
        {
            ctx.exec.evaluation_transaction->enlist(method);
        }
        else
        {
            discard();
        }
        finish(method, ctx, accepted_by_parent);
        // A trailing component or the force assembly can fail after a
        // successful SCF. Keep only diagnostics from a rejected evaluation.
        if (!accepted_by_parent)
            method.status_.converged = false;
        result.converged = method.converged();
    }
    int solve(NddoMethod& method, cuda::Context& ctx, cuda::Frame& frame, int cap, bool nested)
    {
        auto* stream = static_cast<cudaStream_t>(ctx.stream);
        launch(ctx, frame, cap);
        if (!nested)
        {
            finish(method, ctx, true);
            if (!method.converged())
                throw std::runtime_error("CUDA NDDO SCF failed or exhausted its iteration budget");
        }
        if (ctx.exec.forces_requested)
            compute_forces(frame, stream);
        publish(frame, stream, nested, nested && ctx.profile ? ctx.profile->counter(Metric::iterations) : nullptr);
        if (nested)
        {
            awaiting_retrieval = true;
            if (!ctx.exec.initializing_forces && !ctx.exec.trial_evaluation)
                stage(stream);
            return 0; // The exact count is device-owned until parent retrieval.
        }
        if (ctx.exec.forces_requested)
            cuda::throw_if_force_fault(frame);
        result.converged = true;
        return result.iterations;
    }
    struct Policy
    {
        Criterion::DevicePolicy enqueue;
        bool required;
    };
    std::vector<Policy> policies;
    std::mutex mutex;
    std::condition_variable completed;
    std::size_t submitted = 0, retired = 0, terminal = 0;
    void invalidate_graph() noexcept;
    void rotate(const cuda::Frame& frame, cudaStream_t stream, cudaGraphConditionalHandle loop);

    void attach(NddoMethod& method, cuda::Context& ctx, cuda::Frame& frame)
    {
        auto* const stream = static_cast<cudaStream_t>(ctx.stream);
        ensure(frame, stream, ctx.exec.trial_evaluation);
        rows.require(ctx.md.pair_list);
        method.build_borrowed_(ctx, frame);
        try
        {
            setup(frame, stream, method.plan(), method.max_iter(), method.criteria_);
        }
        catch (...)
        {
            method.destroy_borrowed_(ctx, frame);
            throw;
        }
        method.attached_ = &ctx;
    }
    void commit() noexcept;
    void clear_result() noexcept
    {
        result.converged = false;
        result.dipole_debye.reset();
        clear_orbitals();
        result.forces_ev_a.clear();
        result.mulliken_charges.clear();
        result.heat_of_formation_kcal_mol = result.total_energy_ev = result.energy_ha =
            std::numeric_limits<double>::quiet_NaN();
    }
    void discard() noexcept
    {
        pending = forces_valid = false;
        clear_result();
        awaiting_retrieval = false;
    }
    void publish(cuda::Frame& frame, cudaStream_t stream, bool accumulate, unsigned long long* iterations = nullptr);
    void download(cudaStream_t stream);
    void download_orbitals(cudaStream_t stream);
    void clear_orbitals() noexcept;
    int spectrum_work_size = 0;
    void release(bool keep_observers = false) noexcept;

    ATV::semiempirical::NDDOResult result;
    std::array<NddoStep, 4> stages;
    NddoConverged criterion;
    const ATV::semiempirical::SemiEmpiricalMethod method;
    const int charge;
    bool projectors_ready = false;
    bool accepted = false, results_on_host = false, forces_valid = false;
    bool pending = false;
    int unpaired = 0;
};
} // namespace ATV::cuda::semiempirical::internal
