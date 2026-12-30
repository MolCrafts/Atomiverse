/// @file cpu/planewave/internal/davidson.h
/// @brief internal::DavidsonSolver — matrix-free iterative diagonalization.
///
/// Facade-private step helper owned by `cpu::pw::PW`. NOT a
/// `cpu::Component` subclass and never registered into a Plan.
#pragma once

#include "atomiverse/cpu/device/fft_buffer.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/planewave/internal/wave_fft.h"
#include <span>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// @brief Apply H to full complex orbitals on the bound k-sphere.
/// @param ws Workspace with the current local potential and KB projectors.
/// @param psi_g Input columns of ws.n_g coefficients each.
/// @param hpsi_g Separate output columns in the same order.
/// @param work_buf Caller-owned FFT scratch of size `ws.nr`.
/// @param columns Number of orbitals sharing the projector contraction.
void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* hpsi_g,
                fftw_complex* work_buf, int columns = 1);

/// @brief Convenience overload allocating its own FFT scratch per call.
void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* hpsi_g);

struct PWKMesh;

/// Pair opposite momenta only when the kinetic and projector terms respect conjugation.
std::vector<int> conjugate_indices(const PWWorkspace& ws);

/// Packed nonlocal operator and scratch for one fixed k-sphere.
struct PawBlock
{
    int size = 0;
    std::vector<double> d, q;
};

struct ProjectorPanel
{
    std::vector<std::complex<AccReal>> beta;
    std::vector<double> coupling;
    std::vector<double> overlaps;

    std::span<const PawBlock> blocks;
    using Scalar = std::complex<double>;
    std::vector<Scalar> coefficients, weighted, ritz;
    void prepare(PWKPointView point, int bands, std::span<const PawBlock> onsite = {});
    void project(const Scalar* vectors, int ng, int first, int count);
    void add(Scalar* images, int ng, int first, int count, bool metric);
    int orthogonalize(std::vector<Scalar>& basis, std::vector<Scalar>& metric, int ng, int first, int end,
                      bool real_bloch = false, std::vector<int>* dropped = nullptr);
};

/// Hψ and its local potential for the preceding trial Ritz block.
/// Owned by a single spin and k point for one fixed-geometry SCF.
struct TrialImage
{
    std::vector<std::complex<AccReal>> applied;
    xt::xarray<AccReal> potential;
};

/// One representative of a conjugate pair in a real Bloch column.
struct ReflectedPair
{
    int i, j;

    [[nodiscard]] std::complex<AccReal> pack(const std::complex<AccReal>* v) const;
    void expand(std::complex<AccReal> z, std::complex<AccReal>* v) const;
};

/// @brief Apply the bound Hamiltonian to contiguous bands, with one FFT grid per worker.
/// The panel and Fourier indices belong to this k-sphere. A nonempty partner map
/// permits packing pairs of Bloch-real bands in a single complex transform.
/// For PAW, first selects the matching columns of the cached projector coefficients.
void apply_hamiltonian(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* Hpsi_g,
                       fftw_complex* work_buf, int columns, const WaveFFT& fft, ProjectorPanel& panel,
                       std::span<const int> partner = {}, int workers = 1, int first = 0);

/// @brief Block Davidson with FFT-based H·ψ and KB non-local potential.
///
/// Diagonalizes the current-k-point Hamiltonian (T_G diagonal +
/// real-space V_eff + KB projectors) for the lowest `n_bands` states,
/// writing `ws.wfc` and `ws.eigenvalues`.
class DavidsonSolver
{
  public:
    /// @param n_bands  Number of lowest eigenpairs to compute.
    /// @param tol      Band residual norm threshold ‖Hψ − εψ‖₂ [Hartree]; SCF
    ///                 callers pass `band_residual_target(tol)` or a
    ///                 `BandTolerance` value (convergence.h).
    /// @param max_iter Maximum Davidson expansion sweeps.
    /// @param adaptive_restart Retain the full Ritz space when a frozen
    /// solve falls behind the geometric residual reduction needed to finish.
    DavidsonSolver(int n_bands, AccReal tol, int max_iter = 50, bool adaptive_restart = false)
        : n_bands_(n_bands), tol_(tol), max_iter_(max_iter), adaptive_restart_(adaptive_restart)
    {
    }

    /// @brief Size FFT and block scratch for the solve.
    /// @param ws Workspace with the FFT grid.
    /// @param mesh All k-spheres visited by the staged solver.
    /// @param paw Reserve the overlap images of the basis and Ritz vectors.
    void prepare(const PWWorkspace& ws, const PWKMesh* mesh = nullptr, bool paw = false);

    /// @brief Prepare the independent starting pool before SCF launch.
    /// @param ws Workspace bound to one local k point.
    /// @param seeds Geometry-specific cache for this point.
    void prepare_seeds(const PWWorkspace& ws, std::vector<std::complex<AccReal>>& seeds);

    /// @brief Refresh convergence control while retaining FFT scratch.
    /// @param tol Residual tolerance in the workspace's energy units.
    void set_tolerance(AccReal tol) noexcept { tol_ = tol; }

    /// @brief Which trial starts may return an improved, unconverged Ritz block.
    enum class TrialRefinement
    {
        warm_only,
        fixed_warm,    ///< Fixed filling, refine independent starts fully.
        include_seeds, ///< Fixed filling, allow improved seeded starts too.
        full
    };

    /// @brief Diagonalize a frozen norm-conserving Hamiltonian and certify
    /// each requested Ritz pair, retrying a split cluster with extra states.
    /// @param ws Bound k-point and potential. The first n_bands rows are the result.
    void solve_frozen(PWWorkspace& ws);

    /// @brief Diagonalize at the workspace's current k-point G-sphere.
    /// @param ws Plane-wave workspace (bound to the current k-point).
    /// @param seeds Optional orthonormal seed pool owned by one fixed
    /// geometry, k-sphere and band count for the duration of an SCF solve.
    /// @param predict Permit a trial-only start for an intermediate SCF
    /// density. An accepting sweep must always include independent seeds.
    /// @param panel Prepacked operator for the current SCF k-point.
    /// @param refinement Use include_seeds only for unaccepted fixed-occupation
    /// predictions. Full refinement always requires the scheduled residual.
    /// @param occupations Previous smeared filling of this spin and k-point,
    /// used only to judge trial progress. Empty for uniform weights.
    /// @param image Matching norm-conserving trial images in the current sphere representation.
    void step(PWWorkspace& ws, std::vector<std::complex<AccReal>>* seeds = nullptr, bool predict = false,
              ProjectorPanel* panel = nullptr, TrialRefinement refinement = TrialRefinement::warm_only,
              std::span<const AccReal> occupations = {}, TrialImage* image = nullptr);

  private:
    struct Start
    {
        int count;                // Orthonormal starting vectors.
        bool warm;                // They are the last Ritz block alone.
        std::vector<int> partner; // Full-sphere pairing for PAW overlap images.
    };
    /// Prepare the starting basis and pack it with the projectors when Bloch-real.
    Start start_basis_(const PWWorkspace& ws, std::vector<std::complex<AccReal>>* seeds, bool predict,
                       ProjectorPanel* panel, const TrialImage* image);
    /// Compress the starting basis, projectors and kinetic diagonal in the same order.
    void pack_basis_(const PWWorkspace& ws, std::span<const int> partner, int count, const ProjectorPanel& panel);
    /// Restore the full Fourier columns for the caller or a reseeded solve.
    void expand_orbitals_(PWWorkspace& ws);
    /// Turn the images H ψ in `residuals_` into Hψ − εψ and store the energies.
    /// @param first First band to refresh, through the end of eigenvalues.
    /// @return Largest squared residual norm including deferred bands.
    AccReal form_residuals_(PWWorkspace& ws, std::span<const double> eigenvalues, int width, int first);
    /// Update the trial density orbitals, returning false on rank loss.
    bool predict_density_(PWWorkspace& ws, std::span<const AccReal> kinetic);
    /// Replace the basis and its images by the Ritz block.
    void restart_basis_(const PWWorkspace& ws, std::span<const double> eigenvalues, int width);
    /// Recover Hψ = R + ε Sψ for a restart or the next trial.
    void restore_images_(const PWWorkspace& ws, std::span<const double> eigenvalues, int width,
                         std::span<std::complex<AccReal>> images) const;
    /// Apply H to new columns or update a retained trial under a local potential change.
    void apply_block_(PWWorkspace& ws, int first, int end, ProjectorPanel& panel, std::span<const int> partner,
                      std::span<const AccReal> kinetic, int workers, TrialImage* previous);
    /// Select the correction panel before choosing a restart.
    void select_corrections_(AccReal share);
    /// Append orthonormal corrections for the unconverged bands.
    /// @return New number of basis vectors.
    int append_corrections_(std::span<const AccReal> kinetic, std::span<const double> eigenvalues, int count,
                            int capacity, std::span<const int> partner);

    int n_bands_;
    AccReal tol_;
    int max_iter_ = 50;
    bool adaptive_restart_;
    device::FftBuffer<fftw_complex> work_buf_;
    WaveFFT wave_fft_;
    ProjectorPanel panel_;
    std::vector<ReflectedPair> pairs_;
    std::vector<AccReal> kinetic_;
    std::vector<int> bands_, dropped_;
    std::vector<std::complex<AccReal>> basis_, applied_, residuals_;
    std::vector<AccReal> residual_norm2_;
    std::vector<std::complex<double>> metric_, ritz_metric_;
    ProjectorPanel* paw_ = nullptr;
};

} // namespace ATV::cpu::pw::internal
