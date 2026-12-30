/// @file cpu/linalg/internal/diis_mixer.h
/// @brief Gaussian coupled-spin CDIIS, with physical circular history slots.
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace ATV::cpu::linalg::internal
{

/// Bordered Gram solve with reusable LAPACK storage, including the
/// divide-and-conquer fallback for clustered near-zero eigenvalues.
class CdiisWorkspace
{
  public:
    explicit CdiisWorkspace(std::size_t depth);
    /// Scale only the leading count-by-count Gram block. The result lasts until the next solve.
    std::span<const double> solve(const RealMatrix& gram, std::size_t count, double scale = 1.);
    [[nodiscard]] std::span<const double> spectrum() const { return spectrum_; }
    [[nodiscard]] bool projected() const { return projected_; }

  private:
    std::vector<double> h_, a_, v_, spectrum_, rhs_, work_;
    std::vector<int> support_, iwork_;
    bool projected_ = false;
};

/// @brief Gaussian CDIIS coefficient policy; other Pulay callers are unchanged.
/// @param gram Physical-slot residual Gram matrix.
/// @param eigenvalues Optional bordered-system spectrum output.
/// @param projected Optional output: true when any abs(eigenvalue)<1e-14.
/// @param scale Uniform factor for the Gram block only.
/// @return Physical-slot coefficients, without renormalization.
RealVector cdiis_coefficients(const RealMatrix& gram, RealVector* eigenvalues = nullptr, bool* projected = nullptr,
                              double scale = 1.);

/// @brief Joint-spin Fock extrapolation with a rule for singular subspaces.
class DIISMixer
{
  public:
    /// @brief Retain the established generic mixer policy for GPW callers.
    /// @param max_vectors Positive history depth.
    /// @param relative_shift Dimensionless diagonal regularization of the error Gram.
    explicit DIISMixer(int max_vectors = 6, double relative_shift = 0.);

    /// @brief Construct a Gaussian CDIIS history.
    /// @param max_vectors History depth, positive.
    /// @param rollback Retained bookkeeping entries at capacity; 0 disables.
    /// @param damp CDIIS Fock-history damping; errors always remain physical.
    /// @param max_gram_scale Maximum uniform rescaling of small Gram matrices, at least one.
    DIISMixer(int max_vectors, int rollback, double damp, double max_gram_scale = 1.);

    /// @brief Build A^T-A with A=X^T S P F X (or S P F without X).
    /// @param F Unshifted physical AO Fock, Hartree, n by n.
    /// @param P Physical density, n by n.
    /// @param S Overlap, n by n.
    /// @param X Optional immutable orthogonalizer, n by r.
    /// @return Physical error in AO or working coordinates.
    static RealMatrix error(const RealMatrix& F, const RealMatrix& P, const RealMatrix& S,
                            const RealMatrix* X = nullptr);

    /// @brief Reserve product scratch without touching DIIS history.
    /// @param n AO dimension, positive and within BLAS integer limits.
    /// @param r Working rank, 1 through n; n without an orthogonalizer.
    void prepare(std::size_t n, std::size_t r);

    /// @brief Reserve chronological history and solve storage before the first step.
    /// @param n AO dimension of each Fock matrix.
    /// @param r Working rank of each residual.
    /// @param channels One restricted or two coupled spin channels.
    void prepare_history(std::size_t n, std::size_t r, int channels);

    /// @brief Write the physical residual using reusable contiguous scratch.
    /// @param F Physical Fock [Hartree]; P/S are density/overlap.
    /// @param P Physical density, n by n.
    /// @param S AO overlap, n by n.
    /// @param X Optional n by r working transform.
    /// @param result Error A^T-A [Hartree]; never changes history.
    void error_into(const RealMatrix& F, const RealMatrix& P, const RealMatrix& S, const RealMatrix* X,
                    RealMatrix& result);

    /// @brief Left-associated X^T F X using the same product workspace.
    /// @param F Physical or shifted AO operator [Hartree], n by n.
    /// @param X Supplied immutable transform, n by r.
    /// @param out Reusable working matrix, resized to the working rank.
    /// @return Working operator [Hartree]; never pushes or shifts history.
    RealMatrix working_fock(const RealMatrix& F, const RealMatrix& X, RealMatrix out = {});

    /// @brief Push both physical errors and mix both Focks with ONE coefficient vector.
    /// @param F_alpha Alpha Fock, Hartree.
    /// @param e_alpha Alpha physical error.
    /// @param F_beta Beta Fock, Hartree.
    /// @param e_beta Beta physical error.
    /// @param previous_alpha Optional previous Fock for CDIIS damping.
    /// @param previous_beta Optional previous beta Fock for CDIIS damping.
    /// @return Both mixed AO Focks. Invalid input leaves history unchanged.
    std::pair<RealMatrix, RealMatrix> step(const RealMatrix& F_alpha, const RealMatrix& e_alpha,
                                           const RealMatrix& F_beta, const RealMatrix& e_beta,
                                           const RealMatrix* previous_alpha = nullptr,
                                           const RealMatrix* previous_beta = nullptr);

    /// @brief Restricted update with exactly ONE physical error block.
    /// @param F Physical AO Fock, Hartree.
    /// @param e Single physical error.
    /// @param previous Optional previous Fock for damping.
    /// @return Mixed AO Fock.
    RealMatrix step(const RealMatrix& F, const RealMatrix& e, const RealMatrix* previous = nullptr);

    /// @brief Extrapolate in the supplied Fock storage after prepare_history().
    /// @param f Physical Fock [Hartree], replaced only on a successful chronological solve.
    /// @param e Commutator residual [Hartree].
    /// @param b Second Fock [Hartree] for a coupled spin solve.
    /// @param eb Second residual [Hartree], required with b.
    void step_in_place(RealMatrix& f, const RealMatrix& e, RealMatrix* b = nullptr, const RealMatrix* eb = nullptr);

    /// @brief Number of slots admitted to the last solve.
    [[nodiscard]] int size() const { return count_; }
    /// @brief Source head (one past last physical slot, before next wrap).
    [[nodiscard]] int head() const { return head_; }
    /// @brief Physical slots in source bookkeeping order (diagnostic).
    [[nodiscard]] const std::vector<int>& slots() const { return slots_; }
    /// @brief Last active physical-slot Gram (diagnostic).
    [[nodiscard]] const RealMatrix& gram() const { return gram_; }
    /// @brief Last physical-slot coefficients (diagnostic).
    [[nodiscard]] const RealVector& coefficients() const { return coefficients_; }
    /// @brief Last bordered-system eigenvalues (diagnostic).
    [[nodiscard]] const RealVector& eigenvalues() const { return eigenvalues_; }
    /// @brief Whether the last solve retained only abs(w)>1e-14 modes.
    [[nodiscard]] bool projected() const { return projected_; }
    /// @brief Release all history and diagnostic storage; reusable afterwards.
    void reset();

  private:
    std::pair<RealMatrix, RealMatrix> update(const RealMatrix& /*f*/, const RealMatrix& /*e*/, const RealMatrix* /*b*/,
                                             const RealMatrix* /*eb*/, const RealMatrix* /*prev*/,
                                             const RealMatrix* /*prevb*/);
    bool source_ = true;
    RealMatrix bordered_;
    std::vector<int> pivots_;
    int max_vectors_, rollback_;
    double damp_;
    double max_gram_scale_;
    double relative_shift_ = 0.;
    int head_ = 0, count_ = 0, channels_ = 0;
    std::vector<int> slots_;
    std::vector<RealMatrix> fa_, fb_, ea_, eb_;
    RealMatrix work_left_, work_right_, work_square_;
    RealMatrix gram_;
    RealVector coefficients_, eigenvalues_;
    bool projected_ = false;
};
} // namespace ATV::cpu::linalg::internal
