/// @file cpu/planewave/internal/wave_fft.h
/// @brief Band-limited complex FFT of one k-sphere wavefunction, and the
///        reflection pairing of its Fourier modes.
///
/// Shared by `DavidsonSolver` (local potential in H·ψ) and `DensityBuilder`
/// (|ψ|² accumulation).
#pragma once

#include "atomiverse/cpu/planewave/internal/fft.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include <complex>
#include <memory>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// @brief Complex FFT on the bound k-sphere's translated support box.
///
/// V(r)ψ(r) only couples G and G' through G − G', so shifting every sphere
/// mode by the same integer vector (its lower corner) leaves ⟨G|V|G'⟩
/// unchanged. When the shifted sphere fits inside the first half of the x
/// and y axes, `PrunedFFT3D` skips the empty y columns and z sticks. An
/// unprepared instance, or a sphere too wide to fit, uses the workspace's
/// full transform.
class WaveFFT
{
  public:
    /// @brief Plan the pruned transforms for the workspace grid (idempotent
    ///        while the grid is unchanged).
    /// @param ws Workspace whose fft_nx/ny/nz and nr define the grid.
    /// @param planning Effort for a new grid. Existing plans are reused.
    void prepare(const PWWorkspace& ws, PrunedFFT3D::Planning planning = PrunedFFT3D::Planning::estimate);

    /// @brief Translate the workspace's bound k-sphere into the pruned box,
    ///        or fall back to the full transform when it does not fit.
    /// @param ws Workspace bound to the current k-point.
    void bind(const PWWorkspace& ws);

    /// @brief Inverse transform of one band to the (translated) real grid.
    ///        The translation multiplies ψ(r) by a unit phase, so |ψ(r)|² and
    ///        relative phases between bands are those of the exact inverse.
    /// @param ws Workspace bound to the current k-point.
    /// @param psi ws.n_g sphere coefficients.
    /// @param grid ws.nr complex points, `fftw_malloc`-aligned (overwritten).
    void inverse(const PWWorkspace& ws, const std::complex<AccReal>* psi, fftw_complex* grid) const;

    /// @brief T·ψ + V_eff·ψ on the sphere (the local part of H·ψ).
    /// @param ws Workspace with V_eff_r and kinetic energies [Ha].
    /// @param psi ws.n_g sphere coefficients.
    /// @param result ws.n_g output coefficients [Ha].
    /// @param grid ws.nr complex scratch points, `fftw_malloc`-aligned.
    void apply_local(const PWWorkspace& ws, const std::complex<AccReal>* psi, std::complex<AccReal>* result,
                     fftw_complex* grid) const;

  private:
    std::unique_ptr<PrunedFFT3D> pruned_;
    std::vector<int> indices_; // translated grid index per sphere mode
    void scatter_(const PWWorkspace& ws, const std::complex<AccReal>* psi, fftw_complex* grid) const;
    [[nodiscard]] int index(const PWWorkspace& ws, int mode) const;
};

/// @brief Pair each sphere mode with its reflection about the support center.
///
/// With per-axis bounds lo, hi, mode i = (h, k, l) pairs with
/// (lo_h + hi_h − h, lo_k + hi_k − k, lo_l + hi_l − l).
/// @param ws Workspace bound to a k-point.
/// @return partner[i] for every mode, or empty when the sphere is not
///         symmetric about its center (or the grid is inconsistent).
std::vector<int> reflected_modes(const PWWorkspace& ws);

} // namespace ATV::cpu::pw::internal
