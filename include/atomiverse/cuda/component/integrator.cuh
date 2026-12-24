/// @file cuda/component/integrator.cuh
/// @brief cuda::Integrator — time integration (x, v). Kind tag mirroring
///        cpu::Integrator; `require_integrator()` probes this kind.
#pragma once

#include "atomiverse/cuda/component/component.cuh"

namespace ATV {
namespace cuda {

/// @brief Advances positions and/or velocities.
class Integrator : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cuda
} // namespace ATV
