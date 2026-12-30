/// @file cpu/potentials/improper_harmonic.h
/// @brief Signed ImproperHarmonic — V = K(χ − χ₀)² (CPU).
///
/// χ is the improper torsion angle (same plane-normal geometry as a proper
/// dihedral). Topology lives in the improper per-atom columns; energy goes to
/// `kEnergy` / `kEnergyImproper`. Reuses `dihedral_geom` with DihedralCharmm /
/// multi-harmonic.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/improper.h"

namespace ATV::cpu
{

/// @brief Harmonic improper torsion.
///
/// V = K (χ − χ₀)² uses the signed angle χ in [−π, π] and leaves the
/// displacement unwrapped. Conventions with an unsigned angle give different
/// results for a nonzero equilibrium angle.
class ImproperHarmonic : public Improper
{
  public:
    /// @brief Construct from coefficients indexed by improper type.
    /// @param K     Force constants per improper type [run energy units/rad²].
    /// @param chi0  Equilibrium improper angles per type [radians].
    ImproperHarmonic(std::vector<double> K, std::vector<double> chi0);

    [[nodiscard]] std::string name() const override { return "harmonic_improper"; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    friend class ATV::cpu::internal::BondedTypes;
    std::vector<double> K_;
    std::vector<double> chi0_;

    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
