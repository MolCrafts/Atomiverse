/// @file python/src/bindings/frame_guards.h
/// @brief Shared pre-run predicates: what a driver handle's registrations
///        demand of the molpy Frame handed to `run()`.
///
/// Two questions every driver facade asks before it starts a run — "did the
/// user register an electrostatic model?" and "does the frame carry the column
/// that model reads?" — and both answers must be identical whichever loop
/// asks. `MdHandle` and `MinimizeHandle` share the force-source setters
/// (`evaluator_setters.h`), so they inherit the same failure mode: a Coulomb
/// evaluator on a frame with no `charge` column. The predicates live here so
/// the two guards cannot drift; the refusal message itself stays on each
/// handle, in that loop's vocabulary.
#pragma once

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <variant>

#ifdef ATV_HAS_MD
#include "atomiverse/cpu/dynamics/fix_wall_harmonic.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#endif
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/task/task_spec.h"
#include "atomiverse/molpy.hpp"

#ifdef ATV_HAS_MD
/// MD registers concrete faces. Evaluate inspects the same types through Component.
template <typename... Walls>
struct WallTypes
{
    template <typename T>
    static constexpr bool contains = (std::is_same_v<T, Walls> || ...);

    static void open_axis(const ATV::cpu::Component* component, std::array<bool, 3>& axes)
    {
        const auto mark = [&axes](const auto* wall) {
            if (wall)
                axes[wall->axis()] = true;
        };
        (mark(dynamic_cast<const Walls*>(component)), ...);
    }
};
using ConfiningWalls = WallTypes<ATV::cpu::md::FixWallHarmonic, ATV::cpu::md::FixWallLJ93>;
#endif

/// An installed direct slab sum permits open z without a wall.
inline bool is_slab_ewald(const ATV::cpu::Component* component)
{
    const auto* ewald = dynamic_cast<const ATV::cpu::KSpaceEwald*>(component);
    return ewald != nullptr && ewald->slab_factor().has_value();
}

/// @brief Does `block` of a molpy Frame carry the column `key`?
///
/// Check absence here, before the import: `cpu::from_molpy` zero-fills an
/// absent optional column, and an evaluator reads those zeros as values. A
/// run leaves a column it did not compute absent (`Block::unset`), so the
/// answer is the same on the next run.
///
/// @param frame Borrowed molpy Frame handle.
/// @param block Block name, e.g. `"atoms"`.
/// @param key   Column name, e.g. `"charge"`.
/// @return True when that block carries that column.
inline bool has_molpy_column(const molrs::FrameRef& frame, const char* block, std::string_view key)
{
    if (!molrs::frame_has_block(frame, block))
        return false;
    const auto columns = molrs::frame_block_columns(frame, block);
    return std::ranges::any_of(
        columns, [key](const ::rust::String& raw) { return std::string_view{raw.data(), raw.size()} == key; });
}

/// @brief Require molecular identity before the importer assigns default tags.
/// @param frame Borrowed water frame.
inline void require_water_tags(const molrs::FrameRef& frame)
{
    if (!has_molpy_column(frame, "atoms", "tag"))
        throw std::invalid_argument("E3B needs atoms.tag with consecutive O,H,H tags");
}

/// @brief Check the fixed-charge work inputs before importing a molpy frame.
/// @param frame Borrowed frame with electrode types.
/// @param units Active run style. Volt times elementary charge gives eV.
inline void require_charging_work_inputs(const molrs::FrameRef& frame, std::string_view units)
{
    if (units != "metal")
        throw std::invalid_argument("ChargingWork requires units='metal' (energy in eV)");
    if (!has_molpy_column(frame, "atoms", "type_id"))
    {
        throw std::runtime_error("ChargingWork requires atoms.type_id. Add a UInt column "
                                 "of electrode and other atom types before run().");
    }
}

/// @brief Is `P` the mirror of an electrostatic evaluator?
///
/// Every Coulomb style reads per-atom charge: the truncated pair style, the
/// real-space Ewald half and the reciprocal PME half alike. The PME mirror is
/// always compiled (the wire layer does not need `ATV_HAS_KSPACE`), so no
/// build gate belongs here.
///
/// @tparam P One `*Params` mirror type.
/// `FixEfieldParams` belongs here too: the field force is q E, so a missing
/// charge column would silently switch the field off.
template <typename P>
inline constexpr bool is_coulomb_params_v =
    std::is_same_v<P, ATV::cpu::task::PairCoulCutParams> || std::is_same_v<P, ATV::cpu::task::CoulLongParams> ||
    std::is_same_v<P, ATV::cpu::task::PairLJCutCoulLongParams> || std::is_same_v<P, ATV::cpu::task::KSpacePmeParams> ||
    std::is_same_v<P, ATV::cpu::task::KSpacePppmParams> || std::is_same_v<P, ATV::cpu::task::FixEfieldParams>;

/// @brief Is this mirror entry an electrostatic evaluator?
///
/// @tparam Entry A recorded registration — `MDComponentEntry` or
///               `MinimizeComponentEntry`; anything with a `params` variant.
/// @param entry One recorded registration.
/// @return True for `PairCoulCut` / `CoulLong` / `KSpacePME` entries.
template <typename Entry>
bool is_coulomb_entry(const Entry& entry)
{
    return std::visit(
        [](const auto& p) {
            if constexpr (std::is_same_v<std::decay_t<decltype(p)>, ATV::cpu::task::DihedralCharmmParams>)
                return p.weighted();
            return is_coulomb_params_v<std::decay_t<decltype(p)>>;
        },
        entry.params);
}
