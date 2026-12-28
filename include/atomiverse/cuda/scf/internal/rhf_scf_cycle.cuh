/// @file cuda/scf/internal/rhf_scf_cycle.cuh
/// @brief internal::RhfScfCycle — private RHF workspace assembly.
///
/// Owned **only** by `cuda::scf::RHF`. Not a Driver and not a loop: the
/// SCF iteration is `cuda::Driver<scf::Phase>` (`fock → mix → diagonalize
/// → density → check`). This type builds the device workspace and runs exactly
/// one stage per call. The mix stage is a device CDIIS.
#pragma once
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/scf/internal/eri_pair_order.cuh"

#include <memory>
#include <utility>

#include "atomiverse/cuda/scf/internal/convergence_check.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include "atomiverse/cuda/scf/internal/hf_control.cuh"
#include "atomiverse/cuda/scf/internal/rhf_density.cuh"
#include "atomiverse/cuda/scf/internal/rhf_fock.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {
void free_workspace_device(SCFWorkspace& workspace);

/// @brief Private CUDA RHF workspace (not a Driver; owned by RHF only).
///
/// `build` allocates once for the nuclei, basis and charge; `refresh` follows
/// the geometry; `begin` resets the density; each `step_*` is one
/// `scf::Phase`; `iterate` submits them until the device accepts a result.
class RhfScfCycle {
  public:
    /// Transfer device ownership of the standalone response inputs.
    void detach_reference(SCFWorkspace& reference);

    /// @param fock Device integrals of the packed shells.
    /// @param n_occ Doubly occupied orbitals.
    /// @param tol Density residual tolerance [dimensionless].
    /// @param level_shift Virtual level shift λ [Hartree].
    RhfScfCycle(std::unique_ptr<RHFFockDevice> fock, int n_occ, double tol,
                double level_shift);

    /// @brief One-time allocation and upload of the geometry-independent data.
    /// @param response Static dipole response workspace, if requested.
    /// @param response_reference Screen ERIs and compensate Fock transforms for RT-TD.
    void build(void* stream, cuda::Frame& frame,
               bool response_reference = false,
               PolarResponse* response = nullptr);

    /// @brief Start a solve at the current geometry, without waiting.
    /// @param box Cell of the Frame, see `RHFFockDevice::refresh`.
    /// @param positions_bohr Host positions [Bohr]; null reads the Frame.
    void refresh(void* stream, cuda::Frame& frame, const Box& box,
                 EriPairOrder& order, const double* positions_bohr = nullptr);

    /// @brief Zero the density and DIIS history before the first stage.
    /// @param stream CUDA stream (cudaStream_t).
    /// @param gradient_limit Optional RHF occupied–virtual gradient limit [Ha].
    void begin(void* stream, double gradient_limit = 0);

    /// @brief Submit iterations until one is accepted, see `HfControl`.
    template <class Step>
    HfStatus iterate(cuda::Frame& frame, int cap, Step&& step) {
        return control_->iterate(workspace_, nullptr, &frame.scalars->energy,
                                 cap, std::forward<Step>(step));
    }

    /// @brief Device word that keeps the first solver error of this solve.
    int* first_error() { return &control_->status()->failed; }

    /// @brief `scf::Phase::fock` — build the unshifted AO Fock.
    void step_fock(void* stream, cuda::Frame& frame, int step);
    /// @brief `scf::Phase::mix` — CDIIS extrapolation + level shift.
    void step_mix(void* stream, cuda::Frame& frame, int step);
    /// @brief `scf::Phase::diagonalize` — generalized eigenproblem.
    void step_diagonalize(void* stream, cuda::Frame& frame, int step);
    /// @brief `scf::Phase::density` — occupied density + energy.
    void step_density(void* stream, cuda::Frame& frame, int step);
    /// @brief `scf::Phase::check` — convergence and acceptance on the device.
    void step_check(void* stream, cuda::Frame& frame, int step);

    /// @brief Free device workspaces and library handles.
    void destroy();

    /// @brief Device SCF workspace (after `build()`).
    const SCFWorkspace& workspace() const { return workspace_; }

  private:
    double tol_;
    double level_shift_ = 0.0;
    bool built_ = false;

    SCFWorkspace workspace_;

    std::unique_ptr<HfControl> control_;
    std::unique_ptr<EigenSolver> eigen_;
    std::unique_ptr<ConvergenceCheck> convergence_;
    std::unique_ptr<RHFFockDevice> rhf_fock_;
    std::unique_ptr<RHFDensity> rhf_density_;
    std::unique_ptr<DIISMixer> diis_;
};

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
