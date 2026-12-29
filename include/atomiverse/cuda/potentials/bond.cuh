/// @file cuda/potentials/bond.cuh
/// @brief Abstract base for bonded 2-body styles (CUDA).
///
/// Mirror of `cpu::Bond` shape without its owned-tuple selection: a CUDA rank
/// evaluates every tuple of its frame.
#pragma once

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda
{

class Bond : public cuda::Potential
{
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief rRESPA: computes on the `bond` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::bond; }
    [[nodiscard]] Role role() const override { return 0; }
    ~Bond() override = default;

    /* role via Potential/kind base */

    void launch(const LaunchContext& ctx) final { compute(ctx); }

  protected:
    Bond() = default;

    virtual void compute(const LaunchContext& ctx) = 0;
};

} // namespace ATV::cuda
