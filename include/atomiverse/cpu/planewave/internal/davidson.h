/// @file cpu/planewave/internal/davidson.h
/// @brief internal::DavidsonSolver — matrix-free iterative diagonalization.
///
/// Facade-private step helper owned by `cpu::pw::PW`. NOT a
/// `cpu::Component` subclass and never registered into a Plan.
#pragma once

#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include <algorithm>
#include <array>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

/// @brief One H·ψ application on the bound k-sphere of `ws` — the exact
/// code path DavidsonSolver uses (T_G diagonal + real-space V_eff + KB).
/// Shared by the DFPT Sternheimer solver and validation tests.
/// @param work_buf Caller-owned FFT scratch of size `ws.nr`.
void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g, fftw_complex* work_buf);

/// @brief Convenience overload allocating its own FFT scratch per call.
void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g);

/// Complex FFT restricted to a translated box enclosing the current k-sphere.
/// An unprepared instance uses the workspace's full transform.
class WaveFFT {
    std::array<FFTWPlan, 3> forward_, backward_;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    std::vector<int> indices_;
    int index(const PWWorkspace& ws, int i) const;

  public:
    void prepare(const PWWorkspace& ws, fftw_complex* scratch);
    void bind(const PWWorkspace& ws);
    // The translated inverse preserves magnitudes and relative phases.
    void inverse(const PWWorkspace& ws, const std::complex<AccReal>* psi,
                 fftw_complex* grid) const;
    void apply_local(const PWWorkspace& ws, const std::complex<AccReal>* psi,
                     std::complex<AccReal>* result, fftw_complex* grid) const;
};

// Integer reflection about the center of the Fourier support.
std::vector<int> reflected_modes(const PWWorkspace& ws);

/// @brief Block Davidson with FFT-based H·ψ and KB non-local potential.
///
/// Diagonalizes the current-k-point Hamiltonian (T_G diagonal +
/// real-space V_eff + KB projectors) for the lowest `n_bands` states,
/// writing `ws.wfc` and `ws.eigenvalues`.
class DavidsonSolver {
  public:
    /// @param n_bands  Number of lowest eigenpairs to compute.
    /// @param tol      Residual tolerance [Hartree].
    /// @param max_iter Maximum Davidson expansion sweeps.
    DavidsonSolver(int n_bands, AccReal tol = AccReal(1e-8), int max_iter = 50)
        : n_bands_(n_bands), tol_(tol), max_iter_(max_iter) {}

    /// @brief Size the FFT work buffer to the workspace grid (idempotent).
    void prepare(const PWWorkspace& ws);

    /// @brief Refresh convergence control while retaining FFT scratch.
    /// @param tol Residual tolerance in the workspace's energy units.
    void set_tolerance(AccReal tol) noexcept { tol_ = tol; }

    /// Adjust intermediate solves to the previous unmixed density error.
    /// Return true only when the next solve uses the final residual target.
    bool schedule_scf(AccReal residual, AccReal target) noexcept {
        // Match the final band-to-density tolerance ratio on trial sweeps.
        // Enter full refinement once the unmixed density reaches its target.
        tol_ = std::max(target, std::min(AccReal(1e-4), residual / 10));
        return tol_ == target;
    }

    /// @brief Diagonalize at the workspace's current k-point G-sphere.
    /// @param ws Plane-wave workspace (bound to the current k-point).
    /// @param seeds Optional orthonormal seed pool owned by one fixed
    /// geometry, k-sphere and band count for the duration of an SCF solve.
    /// @param predict Permit a trial-only start for an intermediate SCF
    /// density. An accepting sweep must always include independent seeds.
    void step(PWWorkspace& ws,
              std::vector<std::complex<AccReal>>* seeds = nullptr,
              bool predict = false);

  private:
    int n_bands_ = 4;
    AccReal tol_ = AccReal(1e-8);
    int max_iter_ = 50;
    FFTWBuffer<fftw_complex> work_buf_;
    WaveFFT wave_fft_;
};

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
