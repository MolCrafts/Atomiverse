#pragma once

#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "rust/cxx.h"
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ATV::cpu::internal {

using Columns = rust::Vec<rust::String>;

inline bool contains(std::string_view value,
                     std::initializer_list<std::string_view> allowed) {
    for (const std::string_view candidate : allowed)
        if (value == candidate)
            return true;
    return false;
}

inline bool has_column(const Columns& columns, std::string_view key) {
    for (const auto& raw : columns)
        if (std::string_view(raw.data(), raw.size()) == key)
            return true;
    return false;
}

inline int checked_int(std::uint64_t value, std::string_view field) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("cpu::from_molpy: " + std::string(field)
                                 + " does not fit an int");
    return static_cast<int>(value);
}

inline std::span<const std::int32_t>
read_i32(const molrs::FrameRef& src, const AtomViews& views, std::size_t count,
         const char* key, ::rust::Vec<std::int32_t>& owned) {
    std::span<const std::int32_t> values;
    if (auto it = views.integer.find(key); it != views.integer.end()) {
        values = it->second;
    } else {
        owned = molrs::frame_column_i32(src, "atoms", key);
        values = {owned.data(), owned.size()};
    }
    if (values.size() != count)
        throw std::runtime_error("cpu::from_molpy: optional field 'atoms."
                                 + std::string(key)
                                 + "' has the wrong dtype or row count");
    return values;
}

Columns validate_exchange_schema(const molrs::FrameRef& src,
                                 std::span<const std::string_view> elsewhere,
                                 FixedAtoms fixed, bool qm_mask,
                                 bool intermediate);

void copy_geometry(const molrs::FrameRef& src, Frame& frame,
                   const Columns& columns, EmptyHost empty_host,
                   const AtomViews& views, std::span<StorageReal> staging,
                   std::array<bool, 3> reflecting, bool direct);

void copy_atoms(const molrs::FrameRef& src, Frame& frame,
                const Columns& columns, FixedAtoms fixed, bool qm_mask,
                const AtomViews& views);

void copy_topology(const molrs::FrameRef& src, Frame& frame, TagIndex& index,
                   std::span<const TagInt> indexed_tags, SpecialList special,
                   bool qm_mask, const AtomViews& views);

} // namespace ATV::cpu::internal
