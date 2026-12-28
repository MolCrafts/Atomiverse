/// @file src/cpu/frame/molpy_exchange.cpp
/// @brief molpy.Frame <-> canonical CPU block Frame.

#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../io/molpy_meta.h"
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "rust/cxx.h"

namespace ATV {
namespace cpu {

namespace {

bool contains(std::string_view value,
              std::initializer_list<std::string_view> allowed) {
    for (const std::string_view candidate : allowed)
        if (value == candidate)
            return true;
    return false;
}

std::string as_string(const rust::String& value) {
    return {value.data(), value.size()};
}

using Columns = rust::Vec<rust::String>;

Columns
validate_columns(const molrs::FrameRef& src, const char* block,
                 std::initializer_list<std::string_view> allowed,
                 internal::FixedAtoms fixed = internal::FixedAtoms::reject,
                 bool qm_mask = false, bool intermediate = false) {
    if (!molrs::frame_has_block(src, block))
        return {};
    auto columns = molrs::frame_block_columns(src, block);
    for (const rust::String& raw : columns) {
        const std::string column = as_string(raw);
        if (fixed == internal::FixedAtoms::import_mask && column == "fixed")
            continue;
        if (!(intermediate && column == "qm_intermediate")
            && !(qm_mask && column == "qm") && !contains(column, allowed))
            throw std::runtime_error("cpu::from_molpy: unsupported column '"
                                     + std::string(block) + "." + column + "'");
    }
    return columns;
}

Columns validate_exchange_schema(const molrs::FrameRef& src,
                                 std::span<const std::string_view> elsewhere,
                                 internal::FixedAtoms fixed, bool qm_mask,
                                 bool intermediate) {
    for (const rust::String& raw : molrs::frame_block_names(src)) {
        const std::string block = as_string(raw);
        if (!contains(block,
                      {"atoms", "bonds", "angles", "dihedrals", "impropers"})
            && std::ranges::find(elsewhere, block) == elsewhere.end())
            throw std::runtime_error("cpu::from_molpy: unsupported block '"
                                     + block + "'");
    }

    // molpy keeps apart the meanings that once shared `atoms.type`:
    // `atomic_number` (UInt) carries the species Z and `type_id` (UInt, the
    // same convention as bonds/angles `type_id`) the force-field type index;
    // `type` is a String force-field label the caller owns. Atomiverse reads
    // the two integer columns into two Frame columns (`kAtom_atomic_number`,
    // `kAtom_type`). `type` and `element` (the String symbol column molpy's
    // Atomistic.to_frame() exports) stay in the allow-list — a frame arriving
    // from a molpy tool may legitimately carry them — but are not imported.
    // So do the line-notation facts molpy states on a parsed or embedded
    // molecule (`formal_charge`, `h_count`, `is_aromatic`, and a bond's
    // `bond_type` / `bond_number` class): graph annotations, not physics.
    auto atoms = validate_columns(
        src, "atoms", {"x",       "y",           "z",          "vx",
                       "vy",      "vz",          "fx",         "fy",
                       "fz",      "mass",        "charge",     "atomic_number",
                       "type_id", "type",        "element",    "formal_charge",
                       "h_count", "is_aromatic", "tag",        "ix",
                       "iy",      "iz",          "group_mask", "pw_species"},
        fixed, qm_mask, intermediate);
    validate_columns(
        src, "bonds",
        {"atomi", "atomj", "type_id", "type", "bond_type", "bond_number"});
    validate_columns(src, "angles",
                     {"atomi", "atomj", "atomk", "type_id", "type"});
    validate_columns(src, "dihedrals",
                     {"atomi", "atomj", "atomk", "atoml", "type_id", "type"});
    validate_columns(src, "impropers",
                     {"atomi", "atomj", "atomk", "atoml", "type_id", "type"});
    return atoms;
}

bool has_column(const Columns& columns, std::string_view key) {
    for (const auto& raw : columns)
        if (std::string_view(raw.data(), raw.size()) == key)
            return true;
    return false;
}

/// @brief Read an optional molpy UInt identity column into its int Frame column.
/// @param max Largest value the column may hold (118 for Z).
/// @return False when the source does not carry the column.
bool copy_identity(const molrs::FrameRef& src, const Columns& columns,
                   const char* key, std::uint64_t max, Span<int> destination,
                   int n) {
    if (!has_column(columns, key))
        return false;
    auto values = molrs::frame_column_u64(src, "atoms", key);
    if (values.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("cpu::from_molpy: field 'atoms."
                                 + std::string(key)
                                 + "' has the wrong dtype or row count");
    int* out = destination.data();
    const auto* data = values.data();
    // Keep the conversion loop branch-free. Check the original full-width
    // values and locate the first offending row only on malformed input.
    std::uint64_t largest = 0;
    for (int i = 0; i < n; ++i) {
        largest = std::max(largest, data[i]);
        out[i] = static_cast<int>(data[i]);
    }
    if (largest > max) {
        const auto i = std::find_if(data, data + n,
                                    [max](auto value) { return value > max; })
                       - data;
        throw std::runtime_error(
            "cpu::from_molpy: atoms." + std::string(key) + " row "
            + std::to_string(i) + " is " + std::to_string(data[i])
            + ", above the largest allowed value " + std::to_string(max));
    }
    return true;
}

int checked_int(std::uint64_t value, std::string_view field) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("cpu::from_molpy: " + std::string(field)
                                 + " does not fit an int");
    return static_cast<int>(value);
}

int topology_rows(const molrs::FrameRef& src, const char* block) {
    return molrs::frame_has_block(src, block)
               ? checked_int(molrs::frame_block_n_rows(src, block), block)
               : 0;
}

rust::Vec<std::uint64_t> topology_column(const molrs::FrameRef& src,
                                         const char* block, const char* key,
                                         int n) {
    auto values = molrs::frame_column_u64(src, block, key);
    if (values.size() != static_cast<std::size_t>(n))
        throw std::runtime_error(
            "cpu::from_molpy: topology field '" + std::string(block) + "." + key
            + "' is missing or has the wrong dtype/row count");
    return values;
}

void check_endpoints(std::span<const std::uint64_t> rows, const char* block,
                     const char* key, std::size_t atoms) {
    for (auto row : rows) {
        if (row >= atoms)
            throw std::runtime_error(
                "cpu::from_molpy: " + std::string(block) + "." + key
                + " atom row " + std::to_string(row)
                + " is outside the atoms block; supply zero-based atom rows");
    }
}

std::vector<TagInt> endpoint_tags(const molrs::FrameRef& src, const char* block,
                                  const char* key, int n,
                                  std::span<const TagInt> tags) {
    const auto rows = topology_column(src, block, key, n);
    check_endpoints({rows.data(), rows.size()}, block, key, tags.size());
    std::vector<TagInt> result;
    result.reserve(rows.size());
    for (auto row : rows)
        result.push_back(tags[row]);
    return result;
}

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

std::span<const std::int32_t> read_i32(const molrs::FrameRef& src,
                                       const internal::AtomViews& views,
                                       std::size_t count, const char* key,
                                       ::rust::Vec<std::int32_t>& owned) {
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

void copy_geometry(const molrs::FrameRef& src, Frame& frame,
                   const Columns& columns, internal::EmptyHost empty_host,
                   const internal::AtomViews& views,
                   std::span<StorageReal> staging,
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
        if (required && values.empty()
            && empty_host == internal::EmptyHost::reject)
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

} // namespace

void internal::refresh_geometry(const molrs::FrameRef& src, Frame& frame,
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
    auto* storage = views.storage;
    // Never retain topology, optional dynamic fields or unborrowed
    // spectator data. All other imported values are overwritten below.
    if (storage) {
        storage->reusable = views.integer.contains("tag")
                            && !has_column(columns, "group_mask")
                            && !has_column(columns, "pw_species");
        for (auto key : {"bonds", "angles", "dihedrals", "impropers"})
            if (molrs::frame_has_block(src, key))
                storage->reusable = false;
        for (auto key : {"vx", "vy", "vz", "mass", "charge"})
            if (has_column(columns, key) && !views.real.contains(key))
                storage->reusable = false;
        for (auto key : {"ix", "iy", "iz"})
            if (has_column(columns, key) && !views.integer.contains(key))
                storage->reusable = false;
    }
    const bool reuse = storage && storage->reusable && storage->frame
                       && storage->frame->nlocal() == n
                       && storage->frame->has("atoms", "atomic_number")
                              == has_column(columns, "atomic_number")
                       && storage->frame->has("atoms", "type")
                              == has_column(columns, "type_id");
    Frame frame = reuse ? std::move(*storage->frame) : Frame(n);
    if (storage) {
        storage->frame.reset();
        if (reuse)
            frame.meta = storage->defaults;
        else if (storage->reusable)
            storage->defaults = frame.meta;
    }
    if (views.direct_bonded)
        internal::decode_molpy_meta(src, frame.meta);
    const bool direct = views.direct_bonded && run_profile
                        && ATV::units::frame_profile(frame) == *run_profile;
    if (storage && !direct)
        storage->reusable = false;
    copy_geometry(src, frame, columns, empty_host, views, {}, reflecting,
                  direct);

    // The two identity columns are optional here and travel only when the
    // source carries them: a coarse-grained frame has types and no species,
    // a QM geometry species and no types. An absent one is removed from the
    // Frame rather than zero-filled, so the consumer that needs it throws
    // with the how-to (`atom_field_how_to`) instead of reading a silent 0.
    // molpy converts element symbols only on request
    // (Element::fill_atomic_numbers); `element` alone is never read as Z.
    if ((!reuse || has_column(columns, "atomic_number"))
        && !copy_identity(src, columns, "atomic_number", 118,
                          frame.span(kAtom_atomic_number), n))
        frame.block("atoms").erase(kAtom_atomic_number.key);
    if ((!reuse || has_column(columns, "type_id"))
        && !copy_identity(
            src, columns, "type_id",
            static_cast<std::uint64_t>(std::numeric_limits<int>::max()),
            frame.span(kAtom_type), n))
        frame.block("atoms").erase(kAtom_type.key);

    if (has_column(columns, "pw_species")) {
        frame.block("atoms").insert(kAtomPwSpecies.key,
                                    ColumnSpec{ColDType::Int, 1, ColGroup::Core,
                                               0, kColNone, kDynamicFieldId});
        copy_identity(src, columns, "pw_species",
                      std::numeric_limits<int>::max(),
                      frame.span(kAtomPwSpecies), n);
    }
    if (has_column(columns, "group_mask")) {
        frame.block("atoms").insert(kAtomGroupMask.key,
                                    ColumnSpec{ColDType::Int, 1, ColGroup::Core,
                                               0, kColNone, kDynamicFieldId});
        copy_identity(src, columns, "group_mask",
                      std::numeric_limits<int>::max(),
                      frame.span(kAtomGroupMask), n);
    }

    if (views.qm_intermediate && has_column(columns, "qm_intermediate")) {
        frame.block("atoms").insert(kAtomQmIntermediate.key,
                                    ColumnSpec{ColDType::Int, 1, ColGroup::Core,
                                               0, kColNone, kDynamicFieldId});
        copy_identity(src, columns, "qm_intermediate", 1,
                      frame.span(kAtomQmIntermediate), n);
    }
    if (qm_mask && has_column(columns, "qm")) {
        frame.block("atoms").insert(kAtomQm.key,
                                    ColumnSpec{ColDType::Int, 1, ColGroup::Core,
                                               0, kColNone, kDynamicFieldId});
        copy_identity(src, columns, "qm", 1, frame.span(kAtomQm), n);
    }

    if (fixed == FixedAtoms::import_mask && has_column(columns, "fixed")) {
        const auto values = molrs::frame_column_i32(src, "atoms", "fixed");
        if (values.size() != count)
            throw std::runtime_error(
                "Supply one int32 atoms.fixed value per atom");
        frame.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core,
                                              0, kColNone, kDynamicFieldId});
        auto mask = frame.span(ATV::minimizer::kAtomFixed);
        for (int i = 0; i < n; ++i) {
            ATV::minimizer::internal::require_fixed_value(values[i]);
            mask[i] = values[i];
        }
    }

    if (has_column(columns, "tag")) {
        ::rust::Vec<std::int32_t> owned;
        const auto tags = read_i32(src, views, count, "tag", owned);
        std::copy_n(tags.data(), n, frame.span(kAtom_tag).data());
    }

    const int nb = topology_rows(src, "bonds");
    const int na = topology_rows(src, "angles");
    const int nd = topology_rows(src, "dihedrals");
    const int ni = topology_rows(src, "impropers");
    const std::span<const TagInt> tags(frame.span(kAtom_tag).data(), count);
    // Strictly increasing tags prove uniqueness without a hash table. For
    // topology-free runs the runtime builds an index on demand if a
    // mounted component requires one. Standalone imports keep their index.
    const bool topology = nb || na || nd || ni;
    if ((!qm_mask && !views.defer_tag_index) || topology
        || std::adjacent_find(tags.begin(), tags.end(), std::greater_equal<>())
               != tags.end()) {
        // A match at every row also proves uniqueness. Never infer identity
        // from the input object, which molpy callers may edit between runs.
        bool matches = index.size() == count;
        if (matches && !indexed_tags.empty()) {
            matches = std::equal(tags.begin(), tags.end(), indexed_tags.begin(),
                                 indexed_tags.end());
        } else if (matches) {
            const auto& previous = index;
            const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)      \
    reduction(&& : matches)
            for (int i = 0; i < n; ++i) {
                const auto it = previous.find(tags[i]);
                matches = matches && it != previous.end() && it->second == i;
            }
        }
        if (matches) {
            frame.meta.get(kTagIndex).swap(index);
        } else {
            frame.rebuild_tag_index(0, n);
            if (frame.meta.get(kTagIndex).size() != count)
                throw std::runtime_error("cpu::from_molpy: duplicate atom tag; "
                                         "supply unique atom tags");
        }
    }
    if (nb > 0) {
        // Molpy already gives us owner rows. Size the fresh Frame once,
        // then append in input order without resolving each tag back to a row.
        rust::Vec<std::uint64_t> owner_data, partner_data, kind_data;
        const auto bond_column = [&](const char* key,
                                     rust::Vec<std::uint64_t>& owned)
            -> std::span<const std::uint64_t> {
            const auto it = views.bonds.find(key);
            if (it != views.bonds.end()
                && it->second.size() == static_cast<std::size_t>(nb))
                return it->second;
            owned = topology_column(src, "bonds", key, nb);
            return {owned.data(), owned.size()};
        };
        const auto owners = bond_column("atomi", owner_data);
        const auto partners = bond_column("atomj", partner_data);
        const auto kind = bond_column("type_id", kind_data);
        check_endpoints(owners, "bonds", "atomi", count);
        check_endpoints(partners, "bonds", "atomj", count);
        auto degrees = frame.span(kAtom_num_bond);
        int width = 0;
        for (auto row : owners)
            width = std::max(width, ++degrees[row]);
        frame.grow_bond_per_atom(width);
        auto counts = frame.span(kAtom_num_bond);
        std::fill_n(counts.data(), n, 0);
        auto atoms = frame.span(kAtom_bond_atom);
        auto types = frame.span(kAtom_bond_type);
        const auto* owner_rows = owners.data();
        const auto* partner_rows = partners.data();
        const auto* type_ids = kind.data();
        for (int k = 0; k < nb; ++k) {
            const int row = static_cast<int>(owner_rows[k]);
            const int slot = counts[row]++;
            atoms(row, slot) = tags[partner_rows[k]];
            types(row, slot) = checked_int(type_ids[k], "topology type_id");
        }
    }
    if (na > 0) {
        auto atomi = endpoint_tags(src, "angles", "atomi", na, tags);
        auto atomj = endpoint_tags(src, "angles", "atomj", na, tags);
        auto atomk = endpoint_tags(src, "angles", "atomk", na, tags);
        auto kind = topology_column(src, "angles", "type_id", na);
        for (int k = 0; k < na; ++k)
            frame.add_angle(atomi[k], atomj[k], atomk[k],
                            checked_int(kind[k], "topology type_id"));
    }
    if (nd > 0) {
        auto atomi = endpoint_tags(src, "dihedrals", "atomi", nd, tags);
        auto atomj = endpoint_tags(src, "dihedrals", "atomj", nd, tags);
        auto atomk = endpoint_tags(src, "dihedrals", "atomk", nd, tags);
        auto atoml = endpoint_tags(src, "dihedrals", "atoml", nd, tags);
        auto kind = topology_column(src, "dihedrals", "type_id", nd);
        for (int k = 0; k < nd; ++k)
            frame.add_dihedral(atomi[k], atomj[k], atomk[k], atoml[k],
                               checked_int(kind[k], "topology type_id"));
    }
    if (ni > 0) {
        auto atomi = endpoint_tags(src, "impropers", "atomi", ni, tags);
        auto atomj = endpoint_tags(src, "impropers", "atomj", ni, tags);
        auto atomk = endpoint_tags(src, "impropers", "atomk", ni, tags);
        auto atoml = endpoint_tags(src, "impropers", "atoml", ni, tags);
        auto kind = topology_column(src, "impropers", "type_id", ni);
        for (int k = 0; k < ni; ++k)
            frame.add_improper(atomi[k], atomj[k], atomk[k], atoml[k],
                               checked_int(kind[k], "topology type_id"));
    }
    if (special == SpecialList::build)
        frame.build_special_list();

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
    for (const auto& col : src.block("atoms").resolve_columns(kColWriteBack)) {
        if (col.cols != 1)
            throw std::runtime_error(
                "to_molpy: kColWriteBack column must be scalar");
        const std::string key{col.key};
        if (views.direct_bonded && views.real.contains(key)
            && contains(key, {"x", "y", "z", "vx", "vy", "vz", "charge"}))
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
    if (!views.direct_bonded || !views.integer.contains("tag")) {
        for (int i = 0; i < n; ++i) {
            if (!std::in_range<std::int32_t>(tags[i]))
                throw std::runtime_error("to_molpy: atom tag does not fit i32");
            values[i] = static_cast<std::int32_t>(tags[i]);
        }
        set_i32("tag", values.get());
    }
    const char* axes[] = {"ix", "iy", "iz"};
    for (int d = 0; d < 3; ++d) {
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
