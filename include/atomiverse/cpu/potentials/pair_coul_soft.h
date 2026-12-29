/// @file cpu/potentials/pair_coul_soft.h
/// @brief Beutler one-leg soft-core Coulomb (CPU).
///
/// Appearance form (create Coulomb as λ → 1):
///   r_λ = (α σ_C⁶ (1−λ)^p + r⁶)^{1/6}
///   V   = λ k_C q_i q_j (1/r_λ − 1/r_c)     for r < r_c
///   F   = λ k_C q_i q_j (r⁴ / r_λ⁷) · r_vec   (fpair form)
///
/// Cutoff is on the raw distance r (PairCoulCut convention). Shift so V(r_c)=0.
///
/// Refs: Beutler et al., Chem. Phys. Lett. 222, 529 (1994);
///       One-leg soft-core Coulomb for free-energy interactions.
#pragma once

#include <array>
#include <bit>
#include <span>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{

/// @brief Soft-core Coulomb pair Potential (CPU).
///
/// Construct with (cutoff, σ_C); optional soft-core α and p (defaults 0.5, 1).
/// Change the coupling with `set_lambda` between Evaluate/MD runs for one-leg FEP.
class PairCoulSoft : public Pair
{
  public:
    /// @brief Set the alchemical coupling, used from the next launch on.
    /// @param lambda Dimensionless, in [0, 1]; below 1 when the soft-core power p < 1.
    /// @throws std::invalid_argument outside that range.
    void set_lambda(double lambda)
    {
        lambda_ = potentials::internal::checked_coupling("PairCoulSoft", lambda, coeffs_.power);
    }
    /// @return The alchemical coupling; 1, the default, is the hard limit.
    [[nodiscard]] double lambda() const { return lambda_; }

    /// @brief Invalidate the initial force when the coupling changes.
    /// @return The bit representation of the dimensionless coupling.
    [[nodiscard]] std::uint64_t force_revision() const override { return std::bit_cast<std::uint64_t>(lambda_); }

    /// @param cutoff  Interaction cutoff on raw r [Å].
    /// @param sigma_c Soft-core length parameter [Å] (> 0).
    /// @param alpha   Soft-core strength (dimensionless, default 0.5).
    /// @param p       Soft-core λ power (dimensionless, default 1).
    /// @throws std::invalid_argument if any length/α/p is non-positive.
    PairCoulSoft(double cutoff, double sigma_c, double alpha = 0.5, double p = 1.0);

    /// @brief The softened Coulomb kernel reads the NEIGHBOUR charge, and a
    /// neighbour is a ghost across every cut.
    ///
    /// `stable`, matching `CoulLong` / `PairLJCutCoulLong`: a fixed-charge
    /// model never changes it, and a fluctuating-charge owner (QEq,
    /// constant-potential electrodes) refreshes ghosts itself through
    /// `ChargePacker` on the self-initiated `ForwardPacker` path.
    /// @return This style's ghost declarations.
    static constexpr std::array kGhosts = {
        GhostField::read_stable(kAtom_charge, "PairCoulSoft"),
    };
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return kGhosts; }

    [[nodiscard]] std::string name() const override { return "coul/soft"; }

    void build(const BuildContext& ctx) override;

    /// @brief Analytic ∂U/∂λ [eV] for the last compute() (single config).
    /// @return Sum of per-pair ∂V/∂λ at the last launch geometry.
    [[nodiscard]] double dU_dlambda() const { return dU_dlambda_; }

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    potentials::internal::CoulSoftCoefficients coeffs_;
    double lambda_ = 1;
    double dU_dlambda_ = 0;

    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace ATV::cpu
