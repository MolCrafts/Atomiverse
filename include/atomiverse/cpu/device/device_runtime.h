/// @file cpu/device/device_runtime.h
/// @brief cpu::device::DeviceRuntime — owns the CPU "device" setup surface:
///        OpenMP thread configuration and the run's `ATV::Profile`.
///
/// backend-mirror-05-dissolve pulled this out of the former CPU execution
/// engine. On CPU the "device" is the host: thread count + profiling. The
/// mirror of `cuda/device/` (streams, device manager) on the CPU backend.
#pragma once

#include "atomiverse/core/profile.h"

namespace ATV {
namespace cpu {

class Context;

namespace device {

/// @brief Owns CPU thread configuration and the run's profile.
class DeviceRuntime {
  public:
    /// @brief A profile at the CPU default level, `ProfileLevel::components`
    ///        (it feeds the end-of-run LAMMPS-style summary).
    DeviceRuntime();

    /// @brief Apply the OpenMP thread count (honouring `ctx.n_threads` when set,
    ///        else adopting the max) and warn once on unbound NUMA threads.
    void configure_threads(Context& ctx);

    /// @brief Publish the profile on the context (`ctx.profile`).
    /// @param ctx The Runtime's context.
    void publish_profile(Context& ctx);

    /// @brief The run's profile. @see core/profile.h
    /// @return The profile.
    Profile& profile() { return profile_; }
    /// @brief The run's profile.
    /// @return The profile.
    const Profile& profile() const { return profile_; }

    /// @brief Select what the profile records and clear its samples (sites
    ///        stay); sticks across runs and re-init.
    /// @param level New level.
    void enable_profiling(ProfileLevel level);

    /// @brief Cap the OpenMP thread count. Must be called before configure_threads.
    void set_threads(Context& ctx, int n);

  private:
    Profile profile_{"cpu", "steady_clock"};
};

} // namespace device
} // namespace cpu
} // namespace ATV
