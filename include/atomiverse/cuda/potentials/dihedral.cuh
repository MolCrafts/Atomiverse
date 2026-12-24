/// @file cuda/potentials/dihedral.cuh
/// @brief LAMMPS-style abstract base for bonded 4-body styles (CUDA).
#pragma once

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/potential.cuh"

#include <cstdint>
#include <functional>
#include <vector>

#include "atomiverse/cuda/component/component.cuh"

namespace ATV {
namespace cuda {

class Dihedral : public cuda::Potential {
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
    Role role() const override { return 0; }
    ~Dihedral() override = default;

    /* role via Potential/kind base */
    /// @brief Capabilities — Energy + Force + Stress. The kernel writes
    ///        per-tuple virial contributions into `frame.scalars->stress[]`
    ///        (see `cuda/potentials/dihedral_multi_harmonic.cu`).

    void launch(const LaunchContext& ctx) final { compute(ctx); }

  protected:
    Dihedral() = default;

    virtual void compute(const LaunchContext& ctx) = 0;

    const std::vector<int>&
    select_owned_tuples(const LaunchContext& ctx, int n_tuples,
                        const std::function<std::int64_t(int)>& owner_tag_of);

  private:
    std::vector<int> owned_;
};

} // namespace cuda
} // namespace ATV
