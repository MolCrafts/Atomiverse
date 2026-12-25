/// @file cpu/device/profile_scope.h
/// @brief CPU `ATV_PROFILE_SCOPE`: a steady-clock scope site of the running
///        component, recorded into the Runtime's `ATV::Profile`.
#pragma once

#include <chrono>
#include <cstdint>

#include "atomiverse/core/profile.h"

namespace ATV {
namespace cpu {

/// @brief RAII interval of one scope site. Two clock reads when the profile
///        records scopes; a null or lower-level profile makes it a no-op.
class ProfileScope {
  public:
    /// @brief Open the scope `site` under `profile->active()`.
    /// @param profile Runtime profile (`ctx.runtime.profile`), may be null.
    /// @param site Interned scope literal.
    ProfileScope(Profile* profile, const ProfileSite& site) noexcept {
        if (profile == nullptr || profile->level() < ProfileLevel::scopes)
            return;
        site_ = profile->scope_site(profile->active(), site.id());
        if (site_ == kNoSite)
            return;
        profile_ = profile;
        t0_ = std::chrono::steady_clock::now();
    }
    /// @brief Close the scope: record the interval (and a trace event).
    ~ProfileScope() {
        if (profile_ == nullptr)
            return;
        const auto t1 = std::chrono::steady_clock::now();
        profile_->record(site_,
                         std::chrono::duration<double>(t1 - t0_).count());
        if (profile_->level() >= ProfileLevel::trace)
            profile_->trace(site_, profile_->step(), ns(t0_), ns(t1));
    }
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;

    /// @brief Nanoseconds of a steady-clock instant since the trace origin.
    /// @param t Instant.
    /// @return Offset [ns].
    std::int64_t ns(std::chrono::steady_clock::time_point t) const noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   t.time_since_epoch())
                   .count()
               - profile_->trace_origin_ns();
    }

  private:
    Profile* profile_ = nullptr;
    SiteId site_ = kNoSite;
    std::chrono::steady_clock::time_point t0_{};
};

} // namespace cpu

/// @brief The scope guard `ATV_PROFILE_SCOPE` builds on CPU.
/// @param profile Runtime profile, may be null.
/// @param site Interned scope literal.
/// @return The RAII guard.
inline cpu::ProfileScope profile_scope(Profile* profile,
                                       const ProfileSite& site) noexcept {
    return cpu::ProfileScope(profile, site);
}

} // namespace ATV
