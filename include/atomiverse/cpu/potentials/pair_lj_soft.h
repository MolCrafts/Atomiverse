/// @file cpu/potentials/pair_lj_soft.h
/// @brief Beutler/GROMACS one-leg soft-core LJ 12-6 (CPU).
///
/// Appearance form (create LJ site as λ → 1):
///   r_λ = (α σ⁶ (1−λ)^p + r⁶)^{1/6}
///   V   = λ [ V_LJ(r_λ) − V_shift ]
///   F_r = λ F_LJ(r_λ) (r / r_λ)^5
///
/// Cutoff is on the raw distance r (PairLJCut convention). V_shift is the
/// hard LJ value at r_c so λ=1 has the shifted PairLJCut limit.
///
/// This is **not** LAMMPS `lj/cut/soft` algebra (different soft-core map).
///
/// Refs: Beutler et al., Chem. Phys. Lett. 222, 529 (1994);
///       GROMACS free-energy interactions (one-leg soft-core).
#pragma once

#include <bit>
#include <string>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV {
namespace cpu {

/// @brief Soft-core Lennard-Jones 12-6 pair Potential (single-type, CPU).
///
/// Construct with (ε, σ, cutoff); optional soft-core α and p (defaults 0.5, 1).
/// Mutate public `lambda` ∈ [0,1] between Evaluate/MD runs for one-leg FEP.
class PairLJSoft : public Pair {
  public:
    /// @brief Alchemical coupling (dimensionless). Default 1 = hard LJ limit.
    double lambda = 1.0;

    /// @brief Invalidate the initial force when the coupling changes.
    /// @return The bit representation of the dimensionless coupling.
    std::uint64_t force_revision() const override {
        return std::bit_cast<std::uint64_t>(lambda);
    }

    /// @param epsilon Well depth [eV].
    /// @param sigma   Length scale [Å].
    /// @param cutoff  Interaction cutoff on raw r [Å].
    /// @param alpha   Soft-core strength (dimensionless, default 0.5).
    /// @param p       Soft-core λ power (dimensionless, default 1).
    /// @throws std::invalid_argument if any length/energy/α/p is non-positive.
    PairLJSoft(double epsilon, double sigma, double cutoff, double alpha = 0.5,
               double p = 1.0);

    std::string name() const override { return "lj/soft"; }

    void build(const BuildContext& ctx) override;

    /// @brief Analytic ∂U/∂λ [eV] from the last compute() (fixed geometry).
    double dU_dlambda() const { return dU_dlambda_; }

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    potentials::internal::LJSoftCoefficients coeffs_;
    double dU_dlambda_ = 0;

    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace cpu
} // namespace ATV
