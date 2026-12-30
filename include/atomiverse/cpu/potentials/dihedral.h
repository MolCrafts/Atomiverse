/// @file cpu/potentials/dihedral.h
/// @brief Dihedral Potential base.
#pragma once

#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{

class DihedralPotential : public Potential
{
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief rRESPA: computes on the `dihedral` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::dihedral; }
    void launch(const LaunchContext& ctx) final { compute(ctx); }
    /// A classical bonded term is a pure function of the geometry.
    [[nodiscard]] bool trial_invariant() const override { return true; }

  protected:
    virtual void compute(const LaunchContext& ctx) = 0;
};

using Dihedral = DihedralPotential;

} // namespace ATV::cpu
