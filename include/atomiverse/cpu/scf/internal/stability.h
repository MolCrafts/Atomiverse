/// @file cpu/scf/internal/stability.h
/// @brief **PRIVATE** Seeger-Pople stability analysis over the OrbitalHessian
///        kernel: the lowest eigenvalue of (A + B) per excitation channel —
///        dense eigensolve for small rotation spaces, matrix-free Davidson
///        lowest-root otherwise. Deterministic (fixed start vector, fixed
///        expansion rule, no randomness).
///
/// Classification (real closed-shell reference, Seeger & Pople 1977,
/// DOI 10.1063/1.434318): internal (RHF→RHF) stable ⇔ λ_min[¹(A+B)] ≥ 0;
/// external / triplet (RHF→UHF) stable ⇔ λ_min[³(A+B)] ≥ 0.
#pragma once

#include <array>
#include <functional>

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/orbital_hessian.h"

namespace ATV::cpu::scf::internal
{

/// @brief Lowest-root solver of the (A + B) channel blocks of a borrowed
///        OrbitalHessian. Construction is wiring only; each query solves.
class StabilityAnalysis
{
  public:
    /// @brief Bind the kernel whose (A + B) channels are analyzed.
    /// @param hessian Orbital Hessian kernel (borrowed; must outlive this).
    /// @param dense_threshold Rotation-space size up to which `lowest` uses the dense eigensolve;
    ///        above it, the matrix-free Davidson path.
    explicit StabilityAnalysis(const OrbitalHessian& hessian, int dense_threshold = default_dense_threshold)
        : hessian_(hessian), dense_threshold_(dense_threshold)
    {
    }

    static constexpr int default_dense_threshold = 512;

    /// @brief Lowest eigenvalue of (A + B)_ch — dense for
    ///        n_ov ≤ the dense threshold, Davidson otherwise.
    /// @param ch Excitation channel.
    /// @return λ_min [Hartree].
    [[nodiscard]] double lowest(Channel ch) const;

    /// @brief Dense-path lowest eigenvalue (always builds the n_ov × n_ov
    ///        matrix; parity anchor for the Davidson path).
    /// @param ch Excitation channel.
    /// @return λ_min [Hartree].
    [[nodiscard]] double lowest_dense(Channel ch) const;

    /// @brief Matrix-free Davidson lowest root (σ-vector products only;
    ///        subspace diagonalization via `xt::linalg::eigh`).
    /// @param ch Excitation channel.
    /// @return λ_min [Hartree].
    /// @throws std::runtime_error when Davidson fails to converge within
    ///         the iteration cap (no fallback values).
    [[nodiscard]] double lowest_davidson(Channel ch) const;

    /// Eigenpair of one solve: value [Hartree] + unit-norm vector.
    struct Root
    {
        double value = 0.0;
        RealVector vector;
    };

    /// @brief Solve once for the lowest eigenvalue and its mode.
    /// @param ch Excitation channel.
    /// @return Lowest root [Hartree] and unit vector in ai order.
    [[nodiscard]] Root lowest_pair(Channel ch) const;

    /// @brief Davidson lowest root of any symmetric matrix that is known by its products.
    /// @param diag Approximate diagonal [Hartree], for the start vector and the preconditioner.
    /// @param apply Product of the matrix with a vector.
    /// @param residual_tol Norm of the residual that ends the solve [Hartree]. The error of the eigenvalue is of
    ///        its square.
    /// @return Lowest root [Hartree] and unit vector.
    /// @throws std::runtime_error when the solve does not converge within the iteration cap.
    [[nodiscard]] static Root lowest_root(const RealVector& diag,
                                          const std::function<RealVector(const RealVector&)>& apply,
                                          double residual_tol = 1e-9);

  private:
    [[nodiscard]] Root solve_dense_(Channel ch) const;    ///< Explicit build + eigh.
    [[nodiscard]] Root solve_davidson_(Channel ch) const; ///< Matrix-free lowest root.

    const OrbitalHessian& hessian_; ///< Borrowed kernel.
    int dense_threshold_;
};

class ExactJK;

/// Physical spin potentials J(Pa + Pb) − K(Ps) in one integral traversal.
[[nodiscard]] std::array<RealMatrix, 2> spin_potentials(const ExactJK& jk, const std::array<RealMatrix, 2>& p);

/// Real RHF A+B action without an AO tensor or MO quarter transforms.
class StabilityResponse
{
  public:
    /// Borrow the J/K engine and extract the integer-occupied and virtual MOs.
    StabilityResponse(const SlaterDeterminant& det, const ExactJK& jk);
    /// Apply the channel Hessian to an ai-ordered trial vector.
    [[nodiscard]] RealVector sigma_plus(const RealVector& trial, Channel ch) const;
    /// Lowest Davidson eigenpair with the orbital gaps as preconditioner.
    [[nodiscard]] StabilityAnalysis::Root lowest_pair(Channel ch) const;

  private:
    const ExactJK& jk_;
    RealMatrix occupied_, virtual_;
    RealVector gaps_;
};

} // namespace ATV::cpu::scf::internal
