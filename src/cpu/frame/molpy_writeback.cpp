/// @file src/cpu/frame/molpy_writeback.cpp
/// @brief Export canonical CPU Frame fields to molpy.

#include "../io/molpy_meta.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/units/frame.h"
#include "rust/cxx.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ATV {
namespace cpu {
namespace {

constexpr std::string_view direct_keys[]{"x",  "y",  "z",     "vx",
                                         "vy", "vz", "charge"};

template <typename T>
void write_f64(molrs::FrameRef& dst, const char* key, const T* source, int n) {
    const auto size = static_cast<std::size_t>(n);
    if constexpr (std::is_same_v<T, double>) {
        molrs::frame_set_column_f64(dst, "atoms", key,
                                    ::rust::Slice<const double>(source, size));
    } else {
        const std::vector<double> values(source, source + n);
        molrs::frame_set_column_f64(
            dst, "atoms", key,
            ::rust::Slice<const double>(values.data(), size));
    }
}

} // namespace

void to_molpy(const Frame& src, molrs::FrameRef& dst,
              bool restore_original_units) {
    internal::write_back(src, dst, restore_original_units, {});
}

void internal::write_back(const Frame& src, molrs::FrameRef& dst,
                          bool restore_original_units, const AtomViews& views) {
    if (restore_original_units && ATV::units::has_frame_units(src)) {
        Frame destination;
        internal::decode_molpy_meta(dst, destination.meta);
        if (ATV::units::has_frame_units(destination)) {
            const auto target = ATV::units::frame_profile(destination);
            const auto reference =
                target == "lj" ? ATV::units::reduced_reference(destination)
                               : std::optional<units::ReducedReference>{};
            if (target == "lj" && ATV::units::frame_profile(src) == "lj"
                && ATV::units::reduced_reference(src) != reference
                && !reference)
                throw std::invalid_argument(
                    "to_molpy: destination LJ Frame has no reference identity");
            if (ATV::units::frame_profile(src) != target
                || (target == "lj"
                    && ATV::units::reduced_reference(src) != reference)) {
                const auto converted =
                    ATV::units::convert(src, target, reference);
                to_molpy(converted, dst);
                return;
            }
        }
    }
    const int n = src.nlocal();
    const auto& atoms = src.block("atoms");
    for (const auto& col : atoms.resolve_columns(kColWriteBack)) {
        if (atoms.unset(col.key))
            continue;
        if (col.cols != 1)
            throw std::runtime_error(
                "to_molpy: kColWriteBack column must be scalar");
        const std::string key{col.key};
        if (views.direct_bonded && views.real.contains(key)
            && std::ranges::find(direct_keys, key) != std::end(direct_keys))
            continue;
        if (col.dtype == ColDType::Storage)
            write_f64(dst, key.c_str(),
                      static_cast<const StorageReal*>(col.read_data), n);
        else if (col.dtype == ColDType::Acc)
            write_f64(dst, key.c_str(),
                      static_cast<const AccReal*>(col.read_data), n);
        else
            throw std::runtime_error(
                "to_molpy: kColWriteBack column has unsupported dtype");
    }

    const auto* image = src.span(kAtom_image).data();
    const TagInt* tags = src.span(kAtom_tag).data();
    // The bridge copies each slice synchronously. Reuse one staging
    // column for strided images and for checked narrowing of wide tags.
    const auto size = static_cast<std::size_t>(n);
    auto values = std::make_unique_for_overwrite<std::int32_t[]>(size);
    const auto set_i32 = [&](const char* key, const std::int32_t* data) {
        molrs::frame_set_column_i32(
            dst, "atoms", key, ::rust::Slice<const std::int32_t>(data, size));
    };
    if (!atoms.unset("tag")
        && (!views.direct_bonded || !views.integer.contains("tag"))) {
        for (int i = 0; i < n; ++i) {
            if (!std::in_range<std::int32_t>(tags[i]))
                throw std::runtime_error("to_molpy: atom tag does not fit i32");
            values[i] = static_cast<std::int32_t>(tags[i]);
        }
        set_i32("tag", values.get());
    }
    const char* axes[] = {"ix", "iy", "iz"};
    for (int d = 0; d < 3 && !atoms.unset("image"); ++d) {
        if (views.direct_bonded && views.integer.contains(axes[d]))
            continue;
        for (std::size_t i = 0; i < size; ++i)
            values[i] = image[3 * i + d];
        set_i32(axes[d], values.get());
    }

    // The cell is an OUTPUT of a run under a barostat / cell relaxation, so
    // it crosses back in the same molpy row-major H order the read side uses
    // (h[i * 3 + j] == cell(i, j)). A degenerate cell (default-constructed
    // Box, det == 0) describes no periodic system and molpy rejects it as a
    // singular matrix, so it is skipped rather than pushed across.
    if (src.box.volume() > 0.0) {
        const Mat3& cell = src.box.cell();
        std::array<double, 9> h{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                h[static_cast<std::size_t>(i * 3 + j)] =
                    static_cast<double>(cell(i, j));
        molrs::frame_set_box(
            dst, ::rust::Slice<const double>(h.data(), h.size()),
            ::rust::Slice<const double>(
                std::array<double, 3>{0.0, 0.0, 0.0}.data(), 3),
            ::rust::Slice<const bool>(src.box.periodic().data(), 3));
    }

    auto entries = internal::encode_molpy_meta(src.meta);
    for (auto& entry : entries)
        molrs::frame_set_meta(dst, std::move(entry));
}

} // namespace cpu
} // namespace ATV
