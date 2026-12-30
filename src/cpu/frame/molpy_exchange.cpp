/// @file src/cpu/frame/molpy_exchange.cpp
/// @brief molpy.Frame <-> canonical CPU block Frame.

#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/body_id.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/frame/hirshfeld_ratio.h"
#include "atomiverse/cpu/frame/induced_dipole.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/units/frame.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/longrange/ewald_columns.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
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

namespace ATV::cpu
{

namespace
{

bool contains(std::string_view value, std::initializer_list<std::string_view> allowed)
{
    return std::ranges::find(allowed, value) != allowed.end();
}

std::string as_string(const rust::String& value) { return {value.data(), value.size()}; }

using Columns = rust::Vec<rust::String>;

Columns validate_columns(const molrs::FrameRef& src, const char* block, std::initializer_list<std::string_view> allowed,
                         internal::FixedAtoms fixed = internal::FixedAtoms::reject, bool qm_mask = false,
                         bool intermediate = false, const ColKey<int>* mask = nullptr)
{
    if (!molrs::frame_has_block(src, block))
        return {};
    auto columns = molrs::frame_block_columns(src, block);
    for (const rust::String& raw : columns)
    {
        const std::string column = as_string(raw);
        if (fixed == internal::FixedAtoms::import_mask && column == "fixed")
            continue;
        if (mask && column == mask->key)
            continue;
        if (std::string_view(block) == "atoms" &&
            (internal::is_induced_dipole(column) || column == kAtomHirshfeldRatio.key))
            continue;
#ifdef ATV_HAS_POTENTIALS
        if (std::string_view(block) == "atoms" && internal::is_ewald_column(column))
            continue;
#endif
        if (!(intermediate && column == "qm_intermediate") && !(qm_mask && column == "qm") &&
            !contains(column, allowed))
            throw std::runtime_error("cpu::from_molpy: unsupported column '" + std::string(block) + "." + column + "'");
    }
    return columns;
}

Columns validate_exchange_schema(const molrs::FrameRef& src, std::span<const std::string_view> elsewhere,
                                 internal::FixedAtoms fixed, bool qm_mask, bool intermediate, const ColKey<int>* mask)
{
    for (const rust::String& raw : molrs::frame_block_names(src))
    {
        const std::string block = as_string(raw);
        if (!contains(block, {"atoms", "bonds", "angles", "dihedrals", "impropers"}) &&
            std::ranges::find(elsewhere, block) == elsewhere.end())
            throw std::runtime_error("cpu::from_molpy: unsupported block '" + block + "'");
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
    auto atoms = validate_columns(src, "atoms", {"x",       "y",           "z",          "vx",
                                                 "vy",      "vz",          "fx",         "fy",
                                                 "fz",      "mass",        "charge",     "atomic_number",
                                                 "type_id", "type",        "element",    "formal_charge",
                                                 "h_count", "is_aromatic", "tag",        "ix",
                                                 "iy",      "iz",          "group_mask", "pw_species",
                                                 "mux",     "muy",         "muz",        "tqx",
                                                 "tqy",     "tqz",         "body_id"},
                                  fixed, qm_mask, intermediate, mask);
    validate_columns(src, "bonds", {"atomi", "atomj", "type_id", "type", "bond_type", "bond_number"});
    validate_columns(src, "angles", {"atomi", "atomj", "atomk", "type_id", "type"});
    validate_columns(src, "dihedrals", {"atomi", "atomj", "atomk", "atoml", "type_id", "type"});
    validate_columns(src, "impropers", {"atomi", "atomj", "atomk", "atoml", "type_id", "type"});
    return atoms;
}

bool has_column(const Columns& columns, std::string_view key)
{
    return std::ranges::any_of(columns,
                               [key](const auto& raw) { return std::string_view(raw.data(), raw.size()) == key; });
}

/// @brief Read an optional molpy UInt identity column into its int Frame column.
/// @param max Largest value the column may hold (118 for Z).
/// @return False when the source does not carry the column.
bool copy_identity(const molrs::FrameRef& src, const Columns& columns, const char* key, std::uint64_t max,
                   Span<int> destination, int n)
{
    if (!has_column(columns, key))
        return false;
    auto values = molrs::frame_column_u64(src, "atoms", key);
    if (values.size() != static_cast<std::size_t>(n))
    {
        throw std::runtime_error("cpu::from_molpy: field 'atoms." + std::string(key) +
                                 "' has the wrong dtype or row count");
    }
    int* out = destination.data();
    const auto* data = values.data();
    for (int i = 0; i < n; ++i)
    {
        if (data[i] > max)
        {
            throw std::runtime_error("cpu::from_molpy: atoms." + std::string(key) + " row " + std::to_string(i) +
                                     " is " + std::to_string(data[i]) + ", above the largest allowed value " +
                                     std::to_string(max));
        }
        out[i] = static_cast<int>(data[i]);
    }
    return true;
}

int checked_int(std::uint64_t value, std::string_view field)
{
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("cpu::from_molpy: " + std::string(field) + " does not fit an int");
    return static_cast<int>(value);
}

int topology_rows(const molrs::FrameRef& src, const char* block)
{
    return molrs::frame_has_block(src, block) ? checked_int(molrs::frame_block_n_rows(src, block), block) : 0;
}

rust::Vec<std::uint64_t> topology_column(const molrs::FrameRef& src, const char* block, const char* key, int n)
{
    auto values = molrs::frame_column_u64(src, block, key);
    if (values.size() != static_cast<std::size_t>(n))
    {
        throw std::runtime_error("cpu::from_molpy: topology field '" + std::string(block) + "." + key +
                                 "' is missing or has the wrong dtype/row count");
    }
    return values;
}

void check_endpoints(std::span<const std::uint64_t> rows, const char* block, const char* key, std::size_t atoms)
{
    for (auto row : rows)
    {
        if (row >= atoms)
        {
            throw std::runtime_error("cpu::from_molpy: " + std::string(block) + "." + key + " atom row " +
                                     std::to_string(row) + " is outside the atoms block; supply zero-based atom rows");
        }
    }
}

std::vector<TagInt> endpoint_tags(const molrs::FrameRef& src, const char* block, const char* key, int n,
                                  std::span<const TagInt> tags)
{
    const auto rows = topology_column(src, block, key, n);
    check_endpoints({rows.data(), rows.size()}, block, key, tags.size());
    std::vector<TagInt> result;
    result.reserve(rows.size());
    for (auto row : rows)
        result.push_back(tags[row]);
    return result;
}

std::span<const std::int32_t> read_i32(const molrs::FrameRef& src, const internal::AtomViews& views, std::size_t count,
                                       const char* key, ::rust::Vec<std::int32_t>& owned)
{
    std::span<const std::int32_t> values;
    if (auto it = views.integer.find(key); it != views.integer.end())
    {
        values = it->second;
    }
    else
    {
        owned = molrs::frame_column_i32(src, "atoms", key);
        values = {owned.data(), owned.size()};
    }
    if (values.size() != count)
    {
        throw std::runtime_error("cpu::from_molpy: optional field 'atoms." + std::string(key) +
                                 "' has the wrong dtype or row count");
    }
    return values;
}

/// The cell of the source; an empty Box when it defines none.
Box import_box(const molrs::FrameRef& src, std::array<bool, 3> reflecting, const internal::AtomViews& views)
{
    if (!molrs::frame_has_box(src))
        return {};
    const auto source = molrs::frame_box(src);
    if (source.h.size() != 9u)
        return {};
    if (std::ranges::any_of(source.origin, [](double value) { return value != 0.0; }))
    {
        throw std::runtime_error("cpu::from_molpy: nonzero box origin is unsupported; "
                                 "translate positions and set origin to zero");
    }
    std::array<bool, 3> periodic{};
    for (int d = 0; d < 3; ++d)
    {
        periodic[d] = source.pbc[d];
        if (!periodic[d] && !reflecting[d] && !views.open_axes[d] && !views.open_solute)
        {
            throw std::runtime_error("cpu::from_molpy: a defined cell requires periodicity "
                                     "or a confining wall on each axis unless an evaluator supports open boundaries");
        }
        if (periodic[d] && reflecting[d])
            throw std::invalid_argument("FixWallReflect: make the wall axis nonperiodic");
    }
    Mat3 cell;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            cell(i, j) = static_cast<AccReal>(source.h[i * 3 + j]);
    }
    return Box(cell, periodic);
}

/// Import a complete optional vector, removing stale rows on a geometry refresh.
void copy_triple(Frame& frame, const Columns& columns, const auto& keys, ColumnSpec spec, const auto& copy_real)
{
    const int n = frame.nlocal();
    const auto present = [&](auto key) { return has_column(columns, key.key); };
    if (!std::ranges::any_of(keys, present))
    {
        for (auto key : keys)
        {
            if (frame.has("atoms", key.key))
                frame.block("atoms").erase(key.key);
        }
        return;
    }
    if (!std::ranges::all_of(keys, present))
    {
        throw std::runtime_error("cpu::from_molpy: supply all three components of atoms." + std::string(keys[0].key) +
                                 ", " + keys[1].key + ", " + keys[2].key);
    }
    for (auto key : keys)
    {
        if (!frame.has("atoms", key.key))
            frame.block("atoms").insert(key.key, spec);
        copy_real(key);
        const auto* values = frame.span(key).data();
        if (!std::all_of(values, values + n, [](auto value) { return std::isfinite(value); }))
            throw std::runtime_error("cpu::from_molpy: expected finite values for atoms." + std::string(key.key));
    }
}

void copy_geometry(const molrs::FrameRef& src, Frame& frame, const Columns& columns, internal::EmptyHost empty_host,
                   const internal::AtomViews& views, std::span<StorageReal> staging, std::array<bool, 3> reflecting,
                   bool direct)
{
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
        if (auto it = views.real.find(key.key); it != views.real.end())
        {
            values = it->second;
        }
        else
        {
            owned = molrs::frame_column_f64(src, "atoms", key.key);
            values = {owned.data(), owned.size()};
        }
        if (required && values.empty() && empty_host == internal::EmptyHost::reject)
        {
            throw std::runtime_error("cpu::from_molpy: required field 'atoms." + std::string(key.key) +
                                     "' is missing or empty");
        }
        if (values.size() != count)
        {
            throw std::runtime_error("cpu::from_molpy: field 'atoms." + std::string(key.key) +
                                     "' has the wrong dtype or row count");
        }
        // Validate all inputs even when ZeroForces will overwrite them or
        // a borrowed spectator column will stay on the molpy Frame.
        if (direct && !required && views.real.contains(key.key))
            return;
        if (required && !staging.empty())
        {
            std::copy_n(values.data(), n, staging.data() + offset);
            offset += count;
            return;
        }
        std::copy_n(values.data(), n, frame.span(key).data());
    };
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        copy_real(key, true);
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz, kAtom_mass, kAtom_charge})
        copy_real(key);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        copy_real(key);

    copy_triple(frame, columns, kPointMoments, kMomentColumn, copy_real);
    copy_triple(frame, columns, kPointTorques, kTorqueColumn, copy_real);

    const auto copy_results = [&](const auto& keys, ColumnSpec spec) {
        for (const auto& key : keys)
        {
            if (!has_column(columns, key.key))
                continue;
            if (!frame.has(key.block, key.key))
                frame.block(key.block).insert(key.key, spec);
            copy_real(key);
        }
    };
    copy_results(std::array{kAtomHirshfeldRatio}, kHirshfeldRatioColumn);
    if (!has_column(columns, kAtomHirshfeldRatio.key) && frame.has("atoms", kAtomHirshfeldRatio.key))
        frame.block("atoms").erase(kAtomHirshfeldRatio.key);
    copy_results(kAtomInducedDipole, kInducedDipoleColumn);
#ifdef ATV_HAS_POTENTIALS
    copy_results(kAtomEwald, kEwaldColumn);
#endif

    // molpy stores ix/iy/iz as i32 (`DType::Int`, core/schema `IX`), the
    // exact width of ATV's per-component `ImageInt`, so images cross with no
    // narrowing; `frame_column_i32` rejects any other column dtype.
    static_assert(std::is_same_v<ImageInt, std::int32_t>, "molpy image columns are i32; ImageInt must match");
    auto* image = frame.span(kAtom_image).data();
    const char* axes[3] = {"ix", "iy", "iz"};
    for (int d = 0; d < 3; ++d)
    {
        if (!has_column(columns, axes[d]))
            continue;
        ::rust::Vec<std::int32_t> owned;
        const auto data = read_i32(src, views, count, axes[d], owned);
        if (direct && views.integer.contains(axes[d]))
            continue;
        for (int i = 0; i < n; ++i)
            image[3 * static_cast<std::size_t>(i) + d] = data[i];
    }

    // An evaluator may still sum into these columns, so they stay allocated;
    // the mark keeps their zeros from reading as given values on export.
    auto& atoms = frame.block("atoms");
    for (const char* key : {"vx", "vy", "vz", "fx", "fy", "fz", "mass", "charge", "tag"})
    {
        if (!has_column(columns, key))
            atoms.mark_unset(key);
    }
    if (std::ranges::none_of(axes, [&](const char* axis) { return has_column(columns, axis); }))
        atoms.mark_unset("image");

    frame.box = import_box(src, reflecting, views);
}

/// Whether the private Frame of a repeated import holds nothing that the next
/// one could miss: topology, optional dynamic fields and unborrowed columns.
bool can_reuse_storage(const molrs::FrameRef& src, const Columns& columns, const internal::AtomViews& views)
{
    if (!views.integer.contains("tag") || has_column(columns, "group_mask") || has_column(columns, "pw_species") ||
        has_column(columns, "body_id") || has_column(columns, "mux") || has_column(columns, "tqx"))
        return false;
    const auto present = [&](const auto& key) { return has_column(columns, key.key); };
    if (present(kAtomHirshfeldRatio) || std::ranges::any_of(kAtomInducedDipole, present))
        return false;
#ifdef ATV_HAS_POTENTIALS
    if (std::ranges::any_of(kAtomEwald, present))
        return false;
#endif
    const auto unborrowed = [&](const auto& borrowed) {
        return [&](const char* key) { return has_column(columns, key) && !borrowed.contains(key); };
    };
    return std::ranges::none_of(std::initializer_list<const char*>{"bonds", "angles", "dihedrals", "impropers"},
                                [&](const char* key) { return molrs::frame_has_block(src, key); }) &&
           std::ranges::none_of(std::initializer_list<const char*>{"vx", "vy", "vz", "mass", "charge"},
                                unborrowed(views.real)) &&
           std::ranges::none_of(std::initializer_list<const char*>{"ix", "iy", "iz"}, unborrowed(views.integer));
}

/// Add the optional int column `key` when the source carries it.
/// @param max Largest value the column may hold.
/// @return False when the source does not carry the column.
bool import_int_column(const molrs::FrameRef& src, const Columns& columns, Frame& frame, const ColKey<int>& key,
                       std::uint64_t max)
{
    if (!has_column(columns, key.key))
        return false;
    // The value belongs to the atom, so it follows its row through a sort.
    frame.block("atoms").insert(key.key, {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    return copy_identity(src, columns, key.key, max, frame.span(key), frame.nlocal());
}

/// Give the Frame a tag index, `index` when it still describes `tags`.
/// @param indexed_tags The tags `index` was built from; empty when unknown.
/// @throws std::runtime_error for a duplicate tag.
void index_tags(Frame& frame, std::span<const TagInt> tags, TagIndex index, std::span<const TagInt> indexed_tags)
{
    const int n = frame.nlocal();
    const std::size_t count = tags.size();
    // A match at every row also proves uniqueness. Never infer identity
    // from the input object, which molpy callers may edit between runs.
    bool matches = index.size() == count;
    if (matches && !indexed_tags.empty())
    {
        matches = std::ranges::equal(tags, indexed_tags);
    }
    else if (matches)
    {
        const auto& previous = index;
        const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1) reduction(&& : matches)
        for (int i = 0; i < n; ++i)
        {
            const auto it = previous.find(tags[i]);
            matches = matches && it != previous.end() && it->second == i;
        }
    }
    if (matches)
    {
        frame.meta.get(kTagIndex).swap(index);
    }
    else
    {
        frame.rebuild_tag_index(0, n);
        if (frame.meta.get(kTagIndex).size() != count)
        {
            throw std::runtime_error("cpu::from_molpy: duplicate atom tag; "
                                     "supply unique atom tags");
        }
    }
}

void scatter_bonds(const molrs::FrameRef& src, const internal::AtomViews& views, Frame& frame,
                   std::span<const TagInt> tags, int nb)
{
    const int n = frame.nlocal();
    // Molpy already gives us owner rows. Size the fresh Frame once,
    // then append in input order without resolving each tag back to a row.
    rust::Vec<std::uint64_t> owner_data;
    rust::Vec<std::uint64_t> partner_data;
    rust::Vec<std::uint64_t> kind_data;
    const auto bond_column = [&](const char* key, rust::Vec<std::uint64_t>& owned) -> std::span<const std::uint64_t> {
        const auto it = views.bonds.find(key);
        if (it != views.bonds.end() && it->second.size() == static_cast<std::size_t>(nb))
            return it->second;
        owned = topology_column(src, "bonds", key, nb);
        return {owned.data(), owned.size()};
    };
    const auto owners = bond_column("atomi", owner_data);
    const auto partners = bond_column("atomj", partner_data);
    const auto kind = bond_column("type_id", kind_data);
    check_endpoints(owners, "bonds", "atomi", tags.size());
    check_endpoints(partners, "bonds", "atomj", tags.size());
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
    for (int k = 0; k < nb; ++k)
    {
        const int row = static_cast<int>(owner_rows[k]);
        const int slot = counts[row]++;
        atoms(row, slot) = tags[partner_rows[k]];
        types(row, slot) = checked_int(type_ids[k], "topology type_id");
    }
}

template <ColGroup Group>
void scatter_centered(const molrs::FrameRef& src, Frame& frame, std::span<const TagInt> tags, int count)
{
    constexpr bool angle = Group == ColGroup::Angle;
    constexpr bool improper = Group == ColGroup::Improper;
    constexpr int stride = angle ? 2 : 3;
    constexpr auto block = angle ? "angles" : improper ? "impropers" : "dihedrals";
    constexpr auto num = angle ? kAtom_num_angle : improper ? kAtom_num_improper : kAtom_num_dihedral;
    const auto atomi = endpoint_tags(src, block, "atomi", count, tags);
    const auto owners = topology_column(src, block, "atomj", count);
    check_endpoints({owners.data(), owners.size()}, block, "atomj", tags.size());
    const auto atomk = endpoint_tags(src, block, "atomk", count, tags);
    std::vector<TagInt> atoml;
    if constexpr (!angle)
        atoml = endpoint_tags(src, block, "atoml", count, tags);
    const auto kind = topology_column(src, block, "type_id", count);
    // J is already an atom row. Size its storage once, then scatter the
    // ordered partner tags directly, preserving input order within each J.
    auto degrees = frame.span(num);
    int width = 0;
    for (auto row : owners)
        width = std::max(width, ++degrees[row]);
    checked_int(static_cast<std::uint64_t>(stride) * width, angle      ? "angle partner stride"
                                                            : improper ? "improper partner stride"
                                                                       : "dihedral partner stride");
    frame.grow_group(Group, width);
    auto counts = frame.span(num);
    std::fill_n(counts.data(), frame.nlocal(), 0);
    auto atoms = frame.span(angle ? kAtom_angle_atom : improper ? kAtom_improper_atom : kAtom_dihedral_atom);
    auto types = frame.span(angle ? kAtom_angle_type : improper ? kAtom_improper_type : kAtom_dihedral_type);
    for (int k = 0; k < count; ++k)
    {
        const int row = static_cast<int>(owners[k]);
        const int slot = counts[row]++;
        atoms(row, stride * slot) = atomi[k];
        atoms(row, stride * slot + 1) = atomk[k];
        if constexpr (!angle)
            atoms(row, stride * slot + 2) = atoml[k];
        types(row, slot) = checked_int(kind[k], "topology type_id");
    }
}

} // namespace

void internal::refresh_geometry(const molrs::FrameRef& src, Frame& frame, std::span<StorageReal> staging)
try
{
    const auto columns = validate_exchange_schema(src, {}, FixedAtoms::reject, false, false, nullptr);
    if (molrs::frame_block_n_rows(src, "atoms") != frame.nlocal())
        throw std::runtime_error("cpu::from_molpy: atom count changed");
    copy_geometry(src, frame, columns, EmptyHost::reject, {}, staging, {}, false);
    // Validate each snapshot independently, without inheriting metadata.
    Frame metadata;
    decode_molpy_meta(src, metadata.meta);
    (void)ATV::units::frame_profile(metadata);
}
catch (const ::rust::Error& e)
{
    throw std::runtime_error(std::string("cpu::from_molpy: ") + e.what());
}

Frame internal::materialize(const molrs::FrameRef& src, EmptyHost empty_host, TagIndex index,
                            std::optional<std::string_view> run_profile, std::span<const std::string_view> elsewhere,
                            FixedAtoms fixed, SpecialList special, bool qm_mask, const AtomViews& views,
                            std::span<const TagInt> indexed_tags, std::array<bool, 3> reflecting,
                            const ColKey<int>* mask)
try
{
    const auto columns = validate_exchange_schema(src, elsewhere, fixed, qm_mask, views.qm_intermediate, mask);
    const std::size_t count = molrs::frame_block_n_rows(src, "atoms");
    const int n = checked_int(count, "atom count");
    auto* storage = views.storage;
    // Never retain topology, optional dynamic fields or unborrowed
    // spectator data. All other imported values are overwritten below.
    if (storage)
    {
        storage->reusable = can_reuse_storage(src, columns, views);
    }
    const bool reuse = (storage != nullptr) && storage->reusable && storage->frame && storage->frame->nlocal() == n &&
                       storage->frame->has("atoms", "atomic_number") == has_column(columns, "atomic_number") &&
                       storage->frame->has("atoms", "type") == has_column(columns, "type_id");
    Frame frame = reuse ? std::move(*storage->frame) : Frame(n);
    if (storage)
    {
        storage->frame.reset();
        if (reuse)
        {
            frame.meta = storage->defaults;
        }
        else if (storage->reusable)
        {
            storage->defaults = frame.meta;
        }
    }
    if (views.direct_bonded)
        internal::decode_molpy_meta(src, frame.meta);
    const bool direct = views.direct_bonded && run_profile && ATV::units::frame_profile(frame) == *run_profile;
    if (storage && !direct)
        storage->reusable = false;
    copy_geometry(src, frame, columns, empty_host, views, {}, reflecting, direct);

    // The two identity columns are optional here and travel only when the
    // source carries them: a coarse-grained frame has types and no species,
    // a QM geometry species and no types. An absent one is removed from the
    // Frame rather than zero-filled, so the consumer that needs it throws
    // with the how-to (`atom_field_how_to`) instead of reading a silent 0.
    // molpy converts element symbols only on request
    // (Element::fill_atomic_numbers); `element` alone is never read as Z.
    if ((!reuse || has_column(columns, "atomic_number")) &&
        !copy_identity(src, columns, "atomic_number", 118, frame.span(kAtom_atomic_number), n))
        frame.block("atoms").erase(kAtom_atomic_number.key);
    if ((!reuse || has_column(columns, "type_id")) &&
        !copy_identity(src, columns, "type_id", static_cast<std::uint64_t>(std::numeric_limits<int>::max()),
                       frame.span(kAtom_type), n))
        frame.block("atoms").erase(kAtom_type.key);

    if (mask)
    {
        if (!has_column(columns, "tag") || !has_column(columns, "charge"))
            throw std::invalid_argument("Supply atoms.tag and atoms.charge with solute membership");
        if (!import_int_column(src, columns, frame, *mask, 1))
            throw std::invalid_argument("Supply binary atoms." + std::string(mask->key));
    }
    constexpr auto any = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    import_int_column(src, columns, frame, kAtomPwSpecies, any);
    import_int_column(src, columns, frame, kAtomBodyId, any);
    import_int_column(src, columns, frame, kAtomGroupMask, any);
    if (views.qm_intermediate)
        import_int_column(src, columns, frame, kAtomQmIntermediate, 1);
    if (qm_mask)
        import_int_column(src, columns, frame, kAtomQm, 1);

    if (fixed == FixedAtoms::import_mask && has_column(columns, "fixed"))
    {
        const auto values = molrs::frame_column_i32(src, "atoms", "fixed");
        if (values.size() != count)
            throw std::runtime_error("Supply one int32 atoms.fixed value per atom");
        frame.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        auto fixed_atoms = frame.span(ATV::minimizer::kAtomFixed);
        for (int i = 0; i < n; ++i)
        {
            ATV::minimizer::internal::require_fixed_value(values[i]);
            fixed_atoms[i] = values[i];
        }
    }

    if (has_column(columns, "tag"))
    {
        ::rust::Vec<std::int32_t> owned;
        const auto tags = read_i32(src, views, count, "tag", owned);
        std::copy_n(tags.data(), n, frame.span(kAtom_tag).data());
    }

    const int nb = topology_rows(src, "bonds");
    const int na = topology_rows(src, "angles");
    const int nd = topology_rows(src, "dihedrals");
    const int ni = topology_rows(src, "impropers");
    const std::span<const TagInt> tags(std::as_const(frame).span(kAtom_tag).data(), count);
    // Strictly increasing tags prove uniqueness without a hash table. For
    // topology-free runs the runtime builds an index on demand if a
    // mounted component requires one. Standalone imports keep their index.
    const bool topology = (nb != 0) || (na != 0) || (nd != 0) || (ni != 0);
    if ((!qm_mask && !views.defer_tag_index) || topology ||
        std::ranges::adjacent_find(tags, std::greater_equal<>()) != tags.end())
    {
        index_tags(frame, tags, std::move(index), indexed_tags);
    }
    if (nb > 0)
        scatter_bonds(src, views, frame, tags, nb);
    if (na > 0)
        scatter_centered<ColGroup::Angle>(src, frame, tags, na);
    if (nd > 0)
        scatter_centered<ColGroup::Dihedral>(src, frame, tags, nd);
    if (ni > 0)
        scatter_centered<ColGroup::Improper>(src, frame, tags, ni);
    if (special == SpecialList::build)
        frame.build_special_list();

    if (!views.direct_bonded)
        internal::decode_molpy_meta(src, frame.meta);
    const auto profile = ATV::units::frame_profile(frame);
    if (run_profile && profile != *run_profile)
        return ATV::units::convert(std::move(frame), *run_profile);
    return frame;
}
catch (const ::rust::Error& e)
{
    throw std::runtime_error(std::string("cpu::from_molpy: ") + e.what());
}

Frame from_molpy(const molrs::FrameRef& src, std::span<const std::string_view> elsewhere)
{
    return internal::materialize(src, internal::EmptyHost::reject, {}, std::nullopt, elsewhere);
}

Frame from_molpy(const molrs::FrameRef& src, std::string_view target_profile)
{
    return ATV::units::convert(from_molpy(src), target_profile);
}

Frame from_molpy_for_run(const molrs::FrameRef& src, std::string_view target_profile,
                         std::span<const std::string_view> elsewhere, std::array<bool, 3> reflecting,
                         std::array<bool, 3> open_axes)
{
    internal::AtomViews views;
    views.open_axes = open_axes;
    return internal::materialize(src, internal::EmptyHost::reject, {}, target_profile, elsewhere,
                                 internal::FixedAtoms::reject, internal::SpecialList::build, false, views, {},
                                 reflecting);
}

} // namespace ATV::cpu
