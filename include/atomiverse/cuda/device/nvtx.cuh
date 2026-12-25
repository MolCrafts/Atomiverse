/// @file cuda/device/nvtx.cuh
/// @brief NVTX v3 annotations of the CUDA backend: one domain
///        ("atomiverse"), one category per `ProfileCategory`, one registered
///        string per profile site.
///
/// Header-only nvtx3 from the CUDA toolkit include directory (no CMake
/// `CUDA::nvtx3` target, so no CMake 3.25 requirement); the library links
/// only `${CMAKE_DL_LIBS}`. Without an attached tool (Nsight Systems,
/// Nsight Compute) every call is a load and a branch, so ranges are emitted
/// whatever the `ProfileLevel` (decision E3 of the profiler design).
/// Ranges come from Backend code only (`cuda::Backend`, the
/// `cuda::ProfileScope` guard, `cuda::md::MultiGpu`); components never emit
/// them. On HIP the layer is a no-op. @see docs/developer/profiling.md
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/profile.h"

#ifndef ATV_GPU_HIP
#include <nvtx3/nvToolsExt.h>
#endif

namespace ATV {
namespace cuda {
namespace nvtx {

#ifndef ATV_GPU_HIP

/// @brief Registered message of a range (null when no tool is attached).
using String = nvtxStringHandle_t;
/// @brief Identity of a start/end range.
using RangeId = nvtxRangeId_t;

/// @brief The "atomiverse" domain, created once with its categories named.
/// @return Domain handle (null when no tool is attached).
inline nvtxDomainHandle_t domain() noexcept {
    static const nvtxDomainHandle_t handle = [] {
        const nvtxDomainHandle_t d = nvtxDomainCreateA("atomiverse");
        for (std::uint32_t c = 0;
             c < static_cast<std::uint32_t>(ProfileCategory::kCount); ++c)
            nvtxDomainNameCategoryA(
                d, c + 1,
                std::string(category_name(static_cast<ProfileCategory>(c)))
                    .c_str());
        return d;
    }();
    return handle;
}

/// @brief Register `text` as a domain string (build time: copies once).
/// @param text Message, e.g. a profile key path.
/// @return Handle for `Range` / `start` (null when no tool is attached).
inline String register_string(const std::string& text) noexcept {
    return nvtxDomainRegisterStringA(domain(), text.c_str());
}

/// @brief ARGB colour of a category, so a timeline groups by section.
/// @param category Category.
/// @return 0xAARRGGBB.
inline std::uint32_t color(ProfileCategory category) noexcept {
    constexpr std::uint32_t kColors[] = {
        0xFF4E79A7u, // pair
        0xFFF28E2Bu, // bond
        0xFFE15759u, // kspace
        0xFF76B7B2u, // neigh
        0xFF59A14Fu, // comm
        0xFFEDC948u, // output
        0xFFB07AA1u, // modify
        0xFFFF9DA7u, // electronic
        0xFF9C755Fu, // other
    };
    const auto i = static_cast<std::size_t>(category);
    return i < sizeof(kColors) / sizeof(kColors[0]) ? kColors[i] : 0xFFBAB0ACu;
}

/// @brief Event attributes of one range.
/// @param message Registered message.
/// @param category Category (NVTX category id = enum value + 1).
/// @param payload Int64 payload (the step for step ranges).
/// @return Attributes.
inline nvtxEventAttributes_t
attributes(String message, ProfileCategory category, BigInt payload) noexcept {
    nvtxEventAttributes_t a{};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.category = static_cast<std::uint32_t>(category) + 1;
    a.colorType = NVTX_COLOR_ARGB;
    a.color = color(category);
    a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
    a.payload.llValue = static_cast<std::int64_t>(payload);
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    a.message.registered = message;
    return a;
}

/// @brief Open a start/end range (not nested: may end in another scope).
/// @param message Registered message.
/// @param category Category.
/// @param payload Int64 payload.
/// @return Range id for `end`.
inline RangeId start(String message, ProfileCategory category,
                     BigInt payload = 0) noexcept {
    const nvtxEventAttributes_t a = attributes(message, category, payload);
    return nvtxDomainRangeStartEx(domain(), &a);
}

/// @brief Close a range opened by `start`.
/// @param id Range id.
inline void end(RangeId id) noexcept { nvtxDomainRangeEnd(domain(), id); }

/// @brief Push a nested range on the calling thread.
/// @param message Registered message.
/// @param category Category.
/// @param payload Int64 payload.
inline void push(String message, ProfileCategory category,
                 BigInt payload = 0) noexcept {
    const nvtxEventAttributes_t a = attributes(message, category, payload);
    nvtxDomainRangePushEx(domain(), &a);
}

/// @brief Pop the innermost range pushed by `push` on the calling thread.
inline void pop() noexcept { nvtxDomainRangePop(domain()); }

/// @brief RAII push/pop range on the calling thread.
class Range {
  public:
    /// @brief Push a range; none for a null message (a site without a
    ///        registered name, e.g. while profiling is off).
    /// @param message Registered message.
    /// @param category Category.
    /// @param payload Int64 payload (the step for step ranges).
    Range(String message, ProfileCategory category, BigInt payload = 0) noexcept
        : pushed_(message != nullptr) {
        if (pushed_)
            push(message, category, payload);
    }
    /// @brief Pop the range if one was pushed.
    ~Range() {
        if (pushed_)
            pop();
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;

  private:
    bool pushed_;
};

#else // ATV_GPU_HIP: annotations are a no-op (decision E3).

using String = const void*;
using RangeId = std::uint64_t;
inline String register_string(const std::string&) noexcept { return nullptr; }
inline RangeId start(String, ProfileCategory, BigInt = 0) noexcept { return 0; }
inline void end(RangeId) noexcept {}
inline void push(String, ProfileCategory, BigInt = 0) noexcept {}
inline void pop() noexcept {}
class Range {
  public:
    Range(String, ProfileCategory, BigInt = 0) noexcept {}
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
};

#endif

} // namespace nvtx
} // namespace cuda
} // namespace ATV
