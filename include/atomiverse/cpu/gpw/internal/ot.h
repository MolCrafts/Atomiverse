/// @file cpu/gpw/internal/ot.h
/// @brief Orbital Transformation (OT) for GPW SCF.
///
/// Conjugate gradients on the total energy (`OtLineSearch`) with the
/// FULL_SINGLE_INVERSE preconditioner (occupied projector and lowest-eigenvalue
/// shift, ENERGY_GAP 0.08 Ha, dense inverse). The closed shell at Γ starts with
/// `OtOrbitalDiis` and ends with Pulay mixing of the Hamiltonian, because a
/// fixed-step DIIS stops at a gradient of about 3.8e-3.
///
/// Parameterization (orthonormality-preserving for any S-tangent `x`,
/// `C0^T S x = 0`):
///   `C(x) = C0 cos(U) + x U^{-1} sin(U)`,  `U = (x^T S x)^{1/2}`.
///
/// References:
///   - VandeVondele & Hutter, J. Chem. Phys. 118, 4365 (2003)
///   - Kühne et al., J. Chem. Phys. 152, 194103 (2020) §VII C
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <functional>
#include <vector>

namespace ATV::cpu::gpw::internal
{

using cpu::linalg::RealMatrix;

/// @brief OT parameterization `C(x) = C0 cos(U) + x sinc(U)`.
RealMatrix ot_parameterize(const RealMatrix& C0, const RealMatrix& x, const RealMatrix& S);

/// @brief FULL_KINETIC OT preconditioner `M = T + S` (geometry-fixed).
class OtPrecond
{
  public:
    OtPrecond(const RealMatrix& T, const RealMatrix& S);
    [[nodiscard]] RealMatrix apply(const RealMatrix& g) const;

  private:
    RealMatrix m_inv_;
};

/// @brief H-aware OT preconditioner.
///
/// Dense product form matching `make_full_single_inverse`:
///   `M = H − 2 (SC)(CᵀHC − ½ I)(SC)ᵀ`, then shift virtuals so the lowest
/// generalized eigenvalue sits at `max(1.5(ε_min−ε_HOMO), energy_gap)`. Dense
/// SPD inverse via eigendecomposition. Default `energy_gap = 0.08` Ha. Built
/// once per OUTER_SCF period.
class OtPrecondSingleInverse
{
  public:
    /// @param H KS matrix [nb×nb] [Ha]
    /// @param S Overlap [nb×nb]
    /// @param C Occupied coeffs [nb×no], `Cᵀ S C = I`
    /// @param energy_gap Minimum virtual shift [Ha]
    OtPrecondSingleInverse(const RealMatrix& H, const RealMatrix& S, const RealMatrix& C, double energy_gap = 0.08);

    [[nodiscard]] RealMatrix apply(const RealMatrix& g) const;

  private:
    RealMatrix m_inv_;
};

/// @brief Lowest generalized eigenvectors of \(HC = SC\varepsilon\).
/// @param H KS matrix [Ha]. @param S Overlap. @param n_occ Occupied columns.
/// @return S-orthonormal occupied orbitals, one per column.
RealMatrix occupied_eigenvectors(const RealMatrix& H, const RealMatrix& S, int n_occ);

/// @brief OT orbital DIIS with a descent check on S-tangent variables.
///
/// History stores `(x_i, e_i)` with `e = −stepsize · P⁻¹ g`. New point
/// `x ← Σ c_i (x_i + e_i)`; if the step is not a descent direction under
/// SAFE_DIIS, fall back to steepest descent `x_cur + e_cur`.
class OtOrbitalDiis
{
  public:
    /// @param depth DIIS history length (default 7)
    /// @param stepsize Fixed OT step (default 0.15)
    explicit OtOrbitalDiis(int depth = 7, double stepsize = 0.15);

    void reset();

    /// @brief One DIIS / SAFE_DIIS step on OT variables (fixed stepsize).
    /// @param x Current OT variables [nb×no] (S-tangent to C0)
    /// @param g Current OT gradient [nb×no]
    /// @param precond_g Preconditioned gradient `P⁻¹ g` (not yet scaled)
    /// @return Updated OT variables [nb×no]
    RealMatrix step(const RealMatrix& x, const RealMatrix& g, const RealMatrix& precond_g);

    /// @brief DIIS search direction for Armijo (re-anchored product path).
    ///
    /// Stores error vectors `e = −P⁻¹ g`, mixes them with Pulay DIIS, and
    /// returns a descent direction `d` (SAFE_DIIS → `−P⁻¹ g` if the mix is
    /// not a descent). Caller applies Armijo / geodesic step on `d`.
    /// @param g OT gradient [nb×no]
    /// @param precond_g `P⁻¹ g` [nb×no]
    /// @return Search direction [nb×no]
    RealMatrix direction(const RealMatrix& g, const RealMatrix& precond_g);

    [[nodiscard]] int depth() const { return depth_; }
    [[nodiscard]] double stepsize() const { return stepsize_; }
    [[nodiscard]] int n_hist() const { return static_cast<int>(hist_e_.size()); }

  private:
    int depth_;
    double stepsize_;
    std::vector<RealMatrix> hist_x_;
    std::vector<RealMatrix> hist_e_;
    std::vector<RealMatrix> hist_g_; ///< gradients for the g·e DIIS metric
};

/// @brief Step length of a conjugate-gradient iteration on the total energy.
///
/// The band energy of a fixed Hamiltonian has the slope of the total energy,
/// but not its curvature: the response of the Hartree and exchange-correlation
/// potentials is missing. The ratio of the two minima varies slowly, so the
/// one of the last search corrects the first trial of the next.
class OtLineSearch
{
  public:
    /// @brief Find a step close to the minimum along a direction.
    /// @param start Energy at zero step [Ha].
    /// @param slope Derivative of the energy at zero step [Ha], negative.
    /// @param band_step Step to the minimum of the band energy, positive.
    /// @param energy Moves by a step from the start and returns the energy [Ha].
    /// @return Energy of the last call, whose step is the accepted one [Ha].
    double minimize(double start, double slope, double band_step, const std::function<double(double)>& energy);

  private:
    double ratio_ = 1.0;
};

// ── Complex (Bloch / multi-k) OT ───────────────────────────────────────────

linalg::CplxMatrix ot_parameterize_k(const linalg::CplxMatrix& C0, const linalg::CplxMatrix& x,
                                     const linalg::CplxMatrix& S);

class OtPrecondSingleInverseK
{
  public:
    OtPrecondSingleInverseK(const linalg::CplxMatrix& H, const linalg::CplxMatrix& S, const linalg::CplxMatrix& C);
    [[nodiscard]] linalg::CplxMatrix apply(const linalg::CplxMatrix& g) const;

  private:
    linalg::CplxMatrix m_inv_;
};

} // namespace ATV::cpu::gpw::internal
