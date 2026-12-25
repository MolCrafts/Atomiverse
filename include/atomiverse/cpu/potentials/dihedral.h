/// @file cpu/potentials/dihedral.h
/// @brief Dihedral Potential base.
#pragma once

#include "atomiverse/cpu/component/potential.h"

namespace ATV {
namespace cpu {

class DihedralPotential : public Potential {
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief rRESPA: computes on the `dihedral` level (LAMMPS `level_dihedral`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::dihedral;
    }
    void launch(const LaunchContext& ctx) final { compute(ctx); }
    /// A classical bonded term is a pure function of the geometry.
    bool trial_invariant() const override { return true; }

  protected:
    virtual void compute(const LaunchContext& ctx) = 0;
};

using Dihedral = DihedralPotential;

} // namespace cpu
} // namespace ATV
