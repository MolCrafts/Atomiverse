/// @file cuda/potentials/dihedral.cuh
/// @brief Abstract base for bonded 4-body styles (CUDA).
#pragma once

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda
{

class Dihedral : public cuda::Potential
{
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief rRESPA: computes on the `dihedral` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::dihedral; }
    [[nodiscard]] Role role() const override { return 0; }
    ~Dihedral() override = default;

    /* role via Potential/kind base */
    /// @brief Capabilities — Energy + Force + Stress. The kernel writes
    ///        per-tuple virial contributions into `frame.scalars->stress[]`
    ///        (see `cuda/potentials/dihedral_multi_harmonic.cu`).

    void launch(const LaunchContext& ctx) final { compute(ctx); }

  protected:
    Dihedral() = default;

    virtual void compute(const LaunchContext& ctx) = 0;
};

} // namespace ATV::cuda
