/// @file cpu/potentials/improper.h
/// @brief Improper Potential base (4-body out-of-plane styles).
#pragma once

#include "atomiverse/cpu/component/potential.h"

namespace ATV {
namespace cpu {

class ImproperPotential : public Potential {
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief rRESPA: computes on the `improper` level (LAMMPS `level_improper`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::improper;
    }
    void launch(const LaunchContext& ctx) final { compute(ctx); }
    /// A classical bonded term is a pure function of the geometry.
    bool trial_invariant() const override { return true; }

  protected:
    virtual void compute(const LaunchContext& ctx) = 0;
};

using Improper = ImproperPotential;

} // namespace cpu
} // namespace ATV
