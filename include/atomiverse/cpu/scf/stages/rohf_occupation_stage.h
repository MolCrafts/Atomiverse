#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf
{

/// @brief Select singly occupied ROHF orbitals after common diagonalization.
class RohfOccupationStage final : public Component
{
  public:
    /// @brief Bind the physical alpha Fock and the mirrored common eigenpairs.
    /// @param n AO dimension.
    /// @param alpha Number of occupied alpha orbitals.
    /// @param beta Number of closed orbitals.
    /// @param f Physical alpha Fock before mixing (Ha).
    /// @param ca Common coefficients, alpha copy.
    /// @param cb Common coefficients, beta copy.
    /// @param ea Effective eigenvalues (Ha), alpha copy.
    /// @param eb Effective eigenvalues (Ha), beta copy.
    RohfOccupationStage(const int& n, const int& alpha, const int& beta, const RealMatrix& f, RealMatrix& ca,
                        RealMatrix& cb, RealVector& ea, RealVector& eb)
        : n_(n), alpha_(alpha), beta_(beta), f_(f), ca_(ca), cb_(cb), ea_(ea), eb_(eb)
    {
    }

    /// @brief Identify the occupation step.
    /// @return Stage name.
    [[nodiscard]] std::string name() const override { return "scf_rohf_occupation"; }

    /// @brief Reserve space for the non-core columns.
    /// @param ctx Driver build context.
    void build(const BuildContext& /*ctx*/) override
    {
        product_.resize(static_cast<size_t>(n_) * (n_ - beta_));
        scores_.resize(n_ - beta_);
        indices_.resize(n_ - beta_);
    }

    /// @brief Keep the closed prefix and rank remaining columns by cᵀ Fα c.
    /// @param ctx Driver launch context.
    void launch(const LaunchContext& ctx) override
    {
        if (!ctx.at(ATV::scf::Phase::diagonalize))
            return;
        const int rank = static_cast<int>(ea_.size());
        if (alpha_ == beta_ || alpha_ >= rank)
            return;
        const int count = rank - beta_;
        const double* c = ca_.data() + static_cast<std::ptrdiff_t>(beta_) * n_;
        linalg::internal::gemm('N', 'N', n_, count, n_, 1., f_.data(), n_, c, n_, 0., product_.data(), n_);
        for (int j = 0; j < count; ++j)
        {
            scores_[j] = std::inner_product(c + static_cast<std::ptrdiff_t>(j) * n_,
                                            c + (static_cast<std::ptrdiff_t>(j) + 1) * n_,
                                            product_.data() + static_cast<std::ptrdiff_t>(j) * n_, 0.);
        }
        // Resolve equal scores by effective energy order, then preserve that
        // order within each space.
        auto begin = indices_.begin();
        auto open_end = begin + (alpha_ - beta_);
        auto end = begin + count;
        std::iota(begin, end, 0);
        std::nth_element(begin, open_end, end,
                         [&](int i, int j) { return scores_[i] == scores_[j] ? i < j : scores_[i] < scores_[j]; });
        if (*std::max_element(begin, open_end) < alpha_ - beta_)
            return;
        std::sort(begin, open_end);
        std::sort(open_end, end);
        // The beta mirror is disposable until both copies are aligned again.
        for (int j = 0; j < count; ++j)
        {
            std::copy_n(c + static_cast<std::ptrdiff_t>(indices_[j]) * n_, n_,
                        cb_.data() + (static_cast<std::ptrdiff_t>(beta_) + j) * n_);
            eb_(beta_ + j) = ea_(beta_ + indices_[j]);
        }
        std::copy_n(cb_.data() + static_cast<std::ptrdiff_t>(beta_) * n_, count * n_,
                    ca_.data() + static_cast<std::ptrdiff_t>(beta_) * n_);
        std::copy_n(eb_.data() + beta_, count, ea_.data() + beta_);
    }

  private:
    const int &n_, &alpha_, &beta_;
    const RealMatrix& f_;
    RealMatrix &ca_, &cb_;
    RealVector &ea_, &eb_;
    std::vector<double> product_, scores_;
    std::vector<int> indices_;
};
} // namespace ATV::cpu::scf
