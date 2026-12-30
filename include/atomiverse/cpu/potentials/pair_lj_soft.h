/// @file cpu/potentials/pair_lj_soft.h
/// @brief Beutler one-leg soft-core LJ 12-6 (CPU).
///
/// Appearance form (create LJ site as λ → 1):
///   r_λ = (α σ⁶ (1−λ)^p + r⁶)^{1/6}
///   V   = λ [ V_LJ(r_λ) − V_shift ]
///   F_r = λ F_LJ(r_λ) (r / r_λ)^5
///
/// Cutoff is on the raw distance r (PairLJCut convention). V_shift is the
/// hard LJ value at r_c so λ=1 has the shifted PairLJCut limit.
///
/// Refs: Beutler et al., Chem. Phys. Lett. 222, 529 (1994);
///       One-leg soft-core LJ for free-energy interactions.
#pragma once

#include <bit>
#include <span>
#include <string>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{

/// @brief Soft-core Lennard-Jones 12-6 pair Potential (single-type, CPU).
///
/// Construct with (ε, σ, cutoff); optional soft-core α and p (defaults 0.5, 1).
/// Change the coupling with `set_lambda` between Evaluate/MD runs for one-leg FEP.
class PairLJSoft : public Pair
{
  public:
    /// @brief Set the alchemical coupling, used from the next launch on.
    /// @param lambda Dimensionless, in [0, 1]; below 1 when the soft-core power p < 1.
    /// @throws std::invalid_argument outside that range.
    void set_lambda(double lambda)
    {
        lambda_ = potentials::internal::checked_coupling("PairLJSoft", lambda, coeffs_.power);
    }
    /// @return The alchemical coupling; 1, the default, is the hard limit.
    [[nodiscard]] double lambda() const { return lambda_; }

    /// @brief Invalidate the initial force when the coupling changes.
    /// @return The bit representation of the dimensionless coupling.
    [[nodiscard]] std::uint64_t force_revision() const override { return std::bit_cast<std::uint64_t>(lambda_); }

    /// @param epsilon Well depth [run energy].
    /// @param sigma   Length scale [run length].
    /// @param cutoff  Interaction cutoff on raw r [run length].
    /// @param alpha   Soft-core strength (dimensionless, default 0.5).
    /// @param p       Soft-core λ power (dimensionless, default 1).
    /// @param cross_only Couple only unlike atoms.group_mask labels (1 or 2). Like pairs stay hard.
    ///                   Set kColMigrate in the column flags so labels follow atoms through sorting.
    /// @throws std::invalid_argument if any length/energy/α/p is non-positive.
    PairLJSoft(double epsilon, double sigma, double cutoff, double alpha = 0.5, double p = 1.0,
               bool cross_only = false);

    /// @brief Whether only pairs across the two groups depend on lambda.
    [[nodiscard]] bool cross_only() const { return cross_only_; }
    [[nodiscard]] bool requires_full_frame() const override { return cross_only_; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;

    [[nodiscard]] std::string name() const override { return "lj/soft"; }

    void build(const BuildContext& ctx) override;

    /// @brief Analytic ∂U/∂λ [run energy] from the last compute() (fixed geometry).
    [[nodiscard]] double dU_dlambda() const { return dU_dlambda_; }

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    potentials::internal::LJSoftCoefficients coeffs_;
    bool cross_only_;
    double lambda_ = 1;
    double dU_dlambda_ = 0;

    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace ATV::cpu
