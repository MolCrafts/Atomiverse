#include "../io/molpy_meta.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/units/frame.h"
#include "molpy_exchange_detail.h"
#include <algorithm>
#include <array>
#include <type_traits>

namespace ATV::cpu::internal {

void copy_geometry(const molrs::FrameRef& src, Frame& frame,
                   const Columns& columns, EmptyHost empty_host,
                   const AtomViews& views, std::span<StorageReal> staging,
                   std::array<bool, 3> reflecting, bool direct) {
    const int n = frame.nlocal();
    const auto count = static_cast<std::size_t>(n);
    if (!staging.empty() && staging.size() != 3 * count)
        throw std::invalid_argument("coordinate staging size mismatch");
    // Copy once into the private Frame. Keep the owned reader for native
    // calls, noncontiguous inputs and molcxx's dtype diagnostics.
    std::size_t offset = 0;
    const auto copy_real = [&](auto key, bool required = false) {
        if (!required && !has_column(columns, key.key))
            return;
        ::rust::Vec<double> owned;
        std::span<const double> values;
        if (auto it = views.real.find(key.key); it != views.real.end()) {
            values = it->second;
        } else {
            owned = molrs::frame_column_f64(src, "atoms", key.key);
            values = {owned.data(), owned.size()};
        }
        if (required && values.empty() && empty_host == EmptyHost::reject)
            throw std::runtime_error("cpu::from_molpy: required field 'atoms."
                                     + std::string(key.key)
                                     + "' is missing or empty");
        if (values.size() != count)
            throw std::runtime_error("cpu::from_molpy: field 'atoms."
                                     + std::string(key.key)
                                     + "' has the wrong dtype or row count");
        // Validate all inputs even when ZeroForces will overwrite them or
        // a borrowed spectator column will stay on the molpy Frame.
        if (direct && !required && views.real.contains(key.key))
            return;
        auto* destination = frame.span(key).data();
        if (required && !staging.empty()) {
            destination = staging.data() + offset;
            offset += count;
        }
        std::copy_n(values.data(), n, destination);
    };
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        copy_real(key, true);
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz, kAtom_mass, kAtom_charge})
        copy_real(key);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        copy_real(key);

    // molpy stores ix/iy/iz as i32 (`DType::Int`, core/schema `IX`), the
    // exact width of ATV's per-component `ImageInt`, so images cross with no
    // narrowing; `frame_column_i32` rejects any other column dtype.
    static_assert(std::is_same_v<ImageInt, std::int32_t>,
                  "molpy image columns are i32; ImageInt must match");
    auto* image = frame.span(kAtom_image).data();
    const char* axes[3] = {"ix", "iy", "iz"};
    for (int d = 0; d < 3; ++d) {
        if (!has_column(columns, axes[d]))
            continue;
        ::rust::Vec<std::int32_t> owned;
        const auto data = read_i32(src, views, count, axes[d], owned);
        if (direct && views.integer.contains(axes[d]))
            continue;
        for (int i = 0; i < n; ++i)
            image[3 * std::size_t(i) + d] = data[i];
    }

    frame.box = Box{};
    if (molrs::frame_has_box(src)) {
        const auto box_data = molrs::frame_box(src);
        const auto& cell_values = box_data.h;
        if (cell_values.size() == 9u) {
            for (const auto value : box_data.origin)
                if (value != 0.0)
                    throw std::runtime_error(
                        "cpu::from_molpy: nonzero box origin is unsupported; "
                        "translate positions and set origin to zero");
            std::array<bool, 3> periodic{};
            for (int d = 0; d < 3; ++d) {
                periodic[d] = box_data.pbc[d];
                if (!periodic[d] && !reflecting[d])
                    throw std::runtime_error(
                        "cpu::from_molpy: a defined cell requires periodicity "
                        "or a reflecting wall on each axis");
                if (periodic[d] && reflecting[d])
                    throw std::invalid_argument(
                        "FixWallReflect: make the wall axis nonperiodic");
            }
            Mat3 cell;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    cell(i, j) = static_cast<AccReal>(cell_values[i * 3 + j]);
            frame.box = Box(cell, periodic);
        }
    }
}

void refresh_geometry(const molrs::FrameRef& src, Frame& frame,
                      std::span<StorageReal> staging) try {
    const auto columns =
        validate_exchange_schema(src, {}, FixedAtoms::reject, false, false);
    if (molrs::frame_block_n_rows(src, "atoms")
        != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("cpu::from_molpy: atom count changed");
    copy_geometry(src, frame, columns, EmptyHost::reject, {}, staging, {},
                  false);
    // Validate each snapshot independently, without inheriting metadata.
    Frame metadata;
    decode_molpy_meta(src, metadata.meta);
    (void)ATV::units::frame_profile(metadata);
} catch (const ::rust::Error& e) {
    throw std::runtime_error(std::string("cpu::from_molpy: ") + e.what());
}

} // namespace ATV::cpu::internal
