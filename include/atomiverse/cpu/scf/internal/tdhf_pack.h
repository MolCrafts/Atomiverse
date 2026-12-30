/// @file cpu/scf/internal/tdhf_pack.h
/// @brief **PRIVATE** TDA and TDHF/RPA eigen-solvers over the `OrbitalHessian` A/B kernel.
///
/// TDA (Hirata & Head-Gordon 1999, DOI 10.1016/S0009-2614(99)01149-5):
/// drop B and solve the Hermitian A X = ω X (CIS on an HF reference), with
/// A·V contracted directly on each block of new trial vectors. Thick
/// restart rotates the retained Ritz vectors and cached products together.
///
/// TDHF/RPA (Dreuw & Head-Gordon 2005, DOI 10.1021/cr0505627; Szabo &
/// Ostlund §7): [[A,B],[−B,−A]](X;Y) = ω(X;Y), solved for real orbitals via
/// the Hermitian reduced form (A−B)^{1/2}(A+B)(A−B)^{1/2} Z = ω² Z. This
/// reduction is well-defined only while (A−B) is positive definite; a
/// negative ω² is an instability of the channel's (A+B) block (triplet instability ⇒ imaginary ω) and
/// throws.
///
/// Small rotation spaces and full RPA spectra solve densely. Other requests
/// run a deterministic matrix-free Davidson (the RPA
/// path is the reduced-subspace scheme of Stratmann, Scuseria & Frisch,
/// J. Chem. Phys. 109, 8218 (1998), DOI 10.1063/1.477483: (A−B) is
/// eigen-decomposed only in the m-dimensional subspace).
#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
#include "atomiverse/cpu/scf/internal/xc_response_kernel.h"
#include "atomiverse/cpu/scf/tdhf.h"

namespace ATV::cpu::scf::internal
{

// Host diagnostics shared by direct and matrix-free RPA solves.
// Inputs are the metric and squared norms accumulated by either backend.
struct TdhfResidual
{
    double metric, plus_squared, minus_squared, norm_squared;
    [[nodiscard]] bool converged(bool singlet, int root, int count) const;
};

/// @brief Lowest-roots excitation solver bound to one channel of a borrowed
///        OrbitalHessian. Construction is wiring only; each call solves.
class TDHFPack
{
  public:
    /// @brief Bind the A/B kernel and the excitation channel to solve.
    ///
    /// HF response uses the defaults. KS response (Casida) scales exact
    /// exchange by the functional's \(\alpha_{\mathrm{hf}}\) and adds the
    /// semi-local kernel K to A and B: (A+B) += 2K, (A−B) unchanged.
    /// @param hessian  Orbital Hessian kernel (borrowed; must outlive this).
    /// @param ch       Excitation channel (singlet or triplet).
    /// @param alpha_hf Exact-exchange fraction in [0, 1].
    /// @param fxc      Optional f^xc kernel bound to the same channel
    ///                 (borrowed; must outlive this).
    TDHFPack(const OrbitalHessian& hessian, Channel ch, double alpha_hf = 1.0, const XcResponseKernel* fxc = nullptr)
        : hessian_(hessian), ch_(ch), alpha_hf_(alpha_hf), fxc_(fxc)
    {
    }

    /// @brief Set the size of the rotation space up to which a dense matrix is solved.
    ///        A full RPA spectrum always uses one.
    /// @param n_rotations Occupied-virtual pairs (>= 0, default 512); 0 always iterates.
    void set_dense_threshold(int n_rotations);
    /// @brief Largest rotation space solved with a dense matrix.
    [[nodiscard]] int dense_threshold() const { return dense_threshold_; }

    /// @brief Lowest excitation roots of one solve.
    struct Roots
    {
        /// @brief Excitation energies ω [Hartree], ascending, size n_states.
        RealVector omega;
        /// @brief Excitation amplitudes X, shape [n_states, n_ov], composite
        ///        index a·n_occ + i (restricted) or consecutive selected pairs by spin (unrestricted). TDA: unit-norm
        ///        rows; RPA: normalized with Y so that XᵀX − YᵀY = 1 per root.
        RealMatrix X;
        /// @brief De-excitation amplitudes Y, shape [n_states, n_ov]
        ///        (dimensionless). Exactly zero for TDA.
        RealMatrix Y;

        /// Expand spin-adapted columns using the result channel.
        void pack(ExcitedStatesResult& result, int no, int nv) const;
        /// Scatter consecutive spin blocks into full orbital indices, leaving excluded pairs zero.
        void pack(ExcitedStatesResult& result, std::array<int, 2> no, std::array<int, 2> nv,
                  std::array<std::span<const Transition>, 2> pairs) const;
    };

    /// @brief Tamm-Dancoff lowest roots: A X = ω X with
    ///        A·v = ½(σ₊(v) + σ₋(v)). Real spectrum on any reference
    ///        (A is Hermitian), including instability-carrying ones.
    /// @param n_states Number of lowest roots (1 ≤ n_states ≤ n_ov).
    /// @return {ω [Hartree], X, Y = 0}.
    /// @throws std::invalid_argument when n_states is outside [1, n_ov].
    /// @throws std::runtime_error on Davidson non-convergence (no fallback).
    [[nodiscard]] Roots tda(int n_states) const;

    /// @brief Full TDHF/RPA lowest roots via the Hermitian reduced form
    ///        (A−B)^{1/2}(A+B)(A−B)^{1/2} Z = ω² Z, back-substituted to
    ///        normalized (X, Y) with XᵀX − YᵀY = 1.
    /// @param pairs Ordered subset from TransitionSpace. Empty selects
    ///        all rotations. Returned amplitudes always use full indexing.
    /// @param n_states Number of lowest roots (1 ≤ n_states ≤ n_ov).
    /// @return {ω [Hartree], X, Y}.
    /// @throws std::invalid_argument when n_states is outside [1, n_ov].
    /// @throws std::runtime_error when (A−B) is not positive definite, when
    ///         a requested ω² is negative beyond the numerical-zero guard
    /// (channel instability ⇒ imaginary ω; the message carries the offending ω² [Hartree²]), or on
    /// Davidson non-convergence.
    [[nodiscard]] Roots rpa(int n_states, std::span<const Transition> pairs = {}) const;

  private:
    [[nodiscard]] Roots tda_dense_(int n_states) const;    ///< Explicit A build + eigh.
    [[nodiscard]] Roots tda_davidson_(int n_states) const; ///< Matrix-free block Davidson.
    [[nodiscard]] Roots rpa_dense_(int n_states, std::span<const Transition> pairs = {}) const; ///< Dense reduced form.
    [[nodiscard]] Roots rpa_davidson_(int n_states) const; ///< Reduced-subspace scheme.
    void check_n_states_(int n_states) const;              ///< [1, n_ov] gate (throws).

    const OrbitalHessian& hessian_;         ///< Borrowed kernel.
    Channel ch_;                            ///< Bound excitation channel.
    double alpha_hf_ = 1.0;                 ///< Exact-exchange fraction.
    const XcResponseKernel* fxc_ = nullptr; ///< Optional f^xc (borrowed).
    int dense_threshold_ = 512;
};

} // namespace ATV::cpu::scf::internal
