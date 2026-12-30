/// @file cpu/scf/internal/density_fitting.h
/// @brief internal::DensityFitting — RI-J / RI-JK workspace over the def2
///        universal JKFIT auxiliary basis.
///
/// Robust Coulomb-metric density fitting (resolution of the identity):
///   (μν|λσ) ≈ Σ_PQ (μν|P) [V⁻¹]_PQ (Q|λσ),   V_PQ = (P|Q),
/// which makes the Coulomb-metric fit error in J second order in the
/// fitting residual (Vahtras, Almlöf, Feyereisen, Chem. Phys. Lett. 213,
/// 514 (1993), DOI 10.1016/0009-2614(93)89151-7). The exchange fit uses
/// the same auxiliary expansion through the half-transformed B tensor
/// (Weigend, PCCP 4, 4285 (2002), DOI 10.1039/B204199P); J-fit accuracy
/// discussion: Weigend, PCCP 8, 1057 (2006), DOI 10.1039/b515623h.
///
/// The workspace lives in the CARTESIAN engine AO space (the same space
/// `ShellBlockPairList` works in): the constructor builds
///   * (μν|P): 3-center Coulomb integrals via `rys_eri_block` with a
///     unit zero-exponent s dummy shell on the 4th center (coefficient 1,
///     unnormalized — a zero-exponent s Gaussian is the constant 1, so the
///     4-center kernel collapses to the 3-center integral),
///   * V_PQ: the 2-center Coulomb metric (dummy shells on both sides),
///   * the Cholesky factorization V = L·Lᵀ and its whitening factor
///     W = L⁻¹ (W·V·Wᵀ = I, V⁻¹ = Wᵀ·W) — the "V^{-1/2}" of the RI-K
///     B route; a near-singular metric throws per `lindep_threshold`,
///   * B^P_μν = Σ_Q W_PQ (μν|Q), stored (n_ao² × n_aux).
///
/// Auxiliary angular convention: def2-universal-jkfit is a SPHERICAL
/// basis family, so the auxiliary index P is transformed to real
/// spherical harmonics (2l+1 per shell, self-normalized against the
/// aux Cartesian overlap exactly like the orbital `internal::IntegralWorkspace::c2s`).
/// This matters beyond bookkeeping: a Cartesian d/f/g aux shell spans
/// extra lower-l functions (e.g. the x²+y²+z² combination of a d shell),
/// so fitting in the raw Cartesian aux span — while still variational — would
/// NOT be the def2-universal-jkfit approximation. The orbital indices μν stay
/// Cartesian; `HamiltonianBuilder` bridges the fitted J/K back to the working
/// (possibly spherical) AO dimension through its existing `to_ao` sandwich.
///
/// All quantities in atomic units (Bohr, Hartree).
#pragma once

#include <utility>
#include <vector>

#include "atomiverse/cpu/scf/internal/basis_workspace.h"

#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/native_integrals.h"

namespace ATV::cpu::scf::internal
{

struct IntegralView;

class DensityFitting
{
  public:
    /// @brief Build the full RI workspace: (μν|P), V_PQ, Cholesky
    ///        whitening factor, and the contracted B tensor.
    /// @param orbital_shells Cartesian engine AO shells (one entry per
    ///        Cartesian component, `internal::IntegralWorkspace::shells` layout);
    ///        centers in Bohr.
    /// @param atoms Atom descriptors (Z + position in Bohr) — the
    ///        auxiliary shells are placed on these centers.
    /// @param aux Auxiliary basis identifier; an atom without a table
    ///        row throws std::runtime_error (no fallback).
    /// @param lindep_threshold Relative metric linear-dependence bound
    ///        (dimensionless): the Cholesky of V throws when
    ///        min(diag L)² < lindep_threshold · max(diag L)² (pivot² is
    ///        the metric-eigenvalue scale).
    DensityFitting(const std::vector<native::Shell>& orbital_shells, const std::vector<native::Atom>& atoms,
                   AuxBasis aux, double lindep_threshold = 1e-10);

    /// @brief Cartesian engine AO dimension of the orbital index.
    /// @return n_ao (dimensionless count).
    [[nodiscard]] int n_ao() const { return n_ao_; }

    /// @brief Spherical auxiliary dimension (Σ 2l+1 over aux shells).
    /// @return n_aux (dimensionless count).
    [[nodiscard]] int n_aux() const { return n_aux_; }

    /// @brief The 2-center Coulomb metric V_PQ = (P|Q) in the spherical
    ///        auxiliary basis [Hartree].
    [[nodiscard]] const RealMatrix& metric() const { return V_; }

    /// @brief The W-contracted 3-center tensor B^P_μν, stored
    ///        (n_ao² × n_aux) with the (μ·n_ao + ν) pair index on the
    ///        rows [Hartree^1/2] — `RealMatrix` is column-major, so each
    ///        auxiliary column is one contiguous n_ao² slice (the M_P
    ///        matrix). Σ_P B_{μν,P} B_{λσ,P} is the fitted (μν|λσ).
    ///        Borrowed by RI-MP2 after SCF convergence.
    [[nodiscard]] const RealMatrix& b_tensor() const { return B_; }

    /// @brief The whitening factor W = L⁻¹ of V = L·Lᵀ: lower-triangular,
    ///        W·V·Wᵀ = I and V⁻¹ = Wᵀ·W [Hartree^-1/2]. This is the
    ///        Cholesky realization of "V^{-1/2}" in the RI-K B route —
    ///        any factor with W·V·Wᵀ = I yields the identical fit.
    [[nodiscard]] const RealMatrix& v_inv_sqrt() const { return W_; }

    /// @brief Fitted Coulomb matrix J[P] via the γ_P route:
    ///        γ = V⁻¹·((μν|Q)·P), J_μν = Σ_P (μν|P) γ_P — evaluated as
    ///        J = B·(Bᵀ·vec(P)) since V⁻¹ = Wᵀ·W.
    /// @param P_total Total density matrix in the Cartesian engine AO
    ///        space [n_ao × n_ao, dimensionless] (RHF: includes the
    ///        factor 2).
    /// @return Fitted Coulomb matrix [n_ao × n_ao, Hartree].
    [[nodiscard]] RealMatrix j_fitted(const RealMatrix& P_total) const;

    /// @brief Fitted exchange matrix via the B half-transform:
    ///        B^P_μi = Σ_ν B^P_μν C_νi, K_μν = Σ_{P,i} B^P_μi B^P_νi.
    /// @param C_occ Occupied orbital coefficients (or any factor with
    ///        P = C·Cᵀ) [n_ao × n_occ, dimensionless].
    /// @return Fitted exchange K[C·Cᵀ] [n_ao × n_ao, Hartree]; with the
    ///         total RHF density factorization (C√occ scaling included)
    ///         this matches `ExactJK`'s normalization
    ///         (F = Hcore + J − 0.5·K for RHF).
    [[nodiscard]] RealMatrix k_fitted(const RealMatrix& C_occ) const;

    /// @brief Fitted exchange for a density without factor form: P is
    ///        eigen-decomposed P = Σ_i λ_i v_i v_iᵀ and K accumulates
    ///        sign(λ_i)·K[√|λ_i| v_i] — exact for any symmetric P, and
    ///        the route the Fock build uses (mid-SCF densities from
    ///        MINAO / damping / ASPC need not be idempotent or carry
    ///        coefficients).
    /// @param P Symmetric density matrix in the Cartesian engine AO
    ///        space [n_ao × n_ao, dimensionless].
    /// @return Fitted exchange K[P] [n_ao × n_ao, Hartree].
    [[nodiscard]] RealMatrix k_fitted_from_density(const RealMatrix& P) const;

    /// @brief Fixed-orbital RI-JK energy derivative, including auxiliary response.
    /// @param ints Integral view of the geometry used to build the fit.
    /// @param alpha Unit-occupation columns in working AO order.
    /// @param beta Null for restricted spin, otherwise beta columns (possibly empty).
    /// @return Nuclear gradient of the two-electron energy [Hartree/Bohr].
    [[nodiscard]] xt::xtensor<double, 2> jk_gradient(const IntegralView& ints, const RealMatrix& alpha,
                                                     const RealMatrix* beta) const;

  private:
    // Rebuild block views from owned shells after any move. Reuse precisely
    // the same (orbital pair, auxiliary shell) screen for T and dT.
    static constexpr double kSchwarzThr = 1e-11;
    ShellList aux_list_;
    std::vector<RealMatrix> aux_c2s_;
    std::vector<int> aux_sph_start_;
    std::vector<std::pair<int, int>> pairs_;
    std::vector<double> q_pair_, q_aux_;

    /// K[C₊] − K[C₋] in one pass over B: columns [0, n_pos) of C enter with
    /// +1, the rest with −1 (level-3 BLAS per auxiliary block).
    [[nodiscard]] RealMatrix k_signed_(const RealMatrix& C, int n_pos) const;

    // Half-open ν support of each μ tile across all auxiliary slices.
    struct Support
    {
        int begin, end;
    };
    static constexpr int kTile = 32;
    std::vector<Support> support_;
    // Coulomb uses the screened block triangle before expansion for exchange.
    std::vector<std::pair<int, int>> pair_rows_;
    RealMatrix packed_B_;
    int n_ao_ = 0;
    int n_aux_ = 0;
    double lindep_threshold_;
    RealMatrix V_; ///< (n_aux × n_aux) spherical Coulomb metric [Hartree].
    RealMatrix W_; ///< (n_aux × n_aux) whitening factor L⁻¹ [Hartree^-1/2].
    RealMatrix B_; ///< (n_ao² × n_aux) W-contracted 3-center tensor
                   ///< [Hartree^1/2]; column-major ⇒ contiguous per-P
                   ///< slices.
};

} // namespace ATV::cpu::scf::internal
