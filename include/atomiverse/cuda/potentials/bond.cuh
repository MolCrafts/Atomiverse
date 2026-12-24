/// @file cuda/potentials/bond.cuh
/// @brief LAMMPS-style abstract base for bonded 2-body styles (CUDA).
///
/// Mirror of `cpu::Bond` shape. No multi-rank DD on the CUDA backend
/// today; `select_owned_tuples` is a shim returning `0..n_bonds-1`
/// until DD lands.
#pragma once

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/potential.cuh"

#include <cstdint>
#include <functional>
#include <vector>

#include "atomiverse/cuda/component/component.cuh"

namespace ATV {
namespace cuda {

class Bond : public cuda::Potential {
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief rRESPA: computes on the `bond` level (LAMMPS `level_bond`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::bond;
    }
    Role role() const override { return 0; }
    ~Bond() override = default;

    /* role via Potential/kind base */

    void launch(const LaunchContext& ctx) final { compute(ctx); }

  protected:
    Bond() = default;

    virtual void compute(const LaunchContext& ctx) = 0;

    /// @brief Indices into `frame.bonds` this rank should evaluate.
    /// CUDA has no MPI DD today — returns `0..n_tuples-1`. Signature
    /// matches `cpu::Bond::select_owned_tuples` so derived classes look
    /// the same on both backends.
    const std::vector<int>&
    select_owned_tuples(const LaunchContext& ctx, int n_tuples,
                        const std::function<std::int64_t(int)>& owner_tag_of);

  private:
    std::vector<int> owned_;
};

} // namespace cuda
} // namespace ATV
