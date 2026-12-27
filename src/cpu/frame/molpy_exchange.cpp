/// @file src/cpu/frame/molpy_exchange.cpp
/// @brief molpy.Frame <-> canonical CPU block Frame.

#include "../io/molpy_meta.h"
#include "atomiverse/cpu/units/frame.h"
#include "molpy_exchange_detail.h"
#include <utility>

namespace ATV::cpu {

Frame internal::materialize(const molrs::FrameRef& src, EmptyHost empty_host,
                            TagIndex index,
                            std::optional<std::string_view> run_profile,
                            std::span<const std::string_view> elsewhere,
                            FixedAtoms fixed, SpecialList special, bool qm_mask,
                            const AtomViews& views,
                            std::span<const TagInt> indexed_tags,
                            std::array<bool, 3> reflecting) try {
    const auto columns = validate_exchange_schema(
        src, elsewhere, fixed, qm_mask, views.qm_intermediate);
    const std::size_t count = molrs::frame_block_n_rows(src, "atoms");
    const int n = checked_int(count, "atom count");
    Frame frame(n);
    if (views.direct_bonded)
        internal::decode_molpy_meta(src, frame.meta);
    const bool direct = views.direct_bonded && run_profile
                        && ATV::units::frame_profile(frame) == *run_profile;
    copy_geometry(src, frame, columns, empty_host, views, {}, reflecting,
                  direct);
    copy_atoms(src, frame, columns, fixed, qm_mask, views);
    copy_topology(src, frame, index, indexed_tags, special, qm_mask, views);

    if (!views.direct_bonded)
        internal::decode_molpy_meta(src, frame.meta);
    const auto profile = ATV::units::frame_profile(frame);
    if (run_profile && profile != *run_profile)
        return ATV::units::convert(std::move(frame), *run_profile);
    return frame;
} catch (const ::rust::Error& e) {
    throw std::runtime_error(std::string("cpu::from_molpy: ") + e.what());
}

Frame from_molpy(const molrs::FrameRef& src,
                 std::span<const std::string_view> elsewhere) {
    return internal::materialize(src, internal::EmptyHost::reject, {},
                                 std::nullopt, elsewhere);
}

Frame from_molpy(const molrs::FrameRef& src, std::string_view target_profile) {
    return ATV::units::convert(from_molpy(src), target_profile);
}

Frame from_molpy_for_run(const molrs::FrameRef& src,
                         std::string_view target_profile,
                         std::span<const std::string_view> elsewhere,
                         std::array<bool, 3> reflecting) {
    return internal::materialize(
        src, internal::EmptyHost::reject, {}, target_profile, elsewhere,
        internal::FixedAtoms::reject, internal::SpecialList::build, false, {},
        {}, reflecting);
}

void to_molpy(const Frame& src, molrs::FrameRef& dst,
              bool restore_original_units) {
    internal::write_back(src, dst, restore_original_units, {});
}

} // namespace ATV::cpu
