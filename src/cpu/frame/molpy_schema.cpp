#include "molpy_exchange_detail.h"
#include <algorithm>

namespace ATV::cpu::internal {

namespace {

std::string as_string(const rust::String& value) {
    return {value.data(), value.size()};
}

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

} // namespace

Columns validate_exchange_schema(const molrs::FrameRef& src,
                                 std::span<const std::string_view> elsewhere,
                                 FixedAtoms fixed, bool qm_mask,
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

} // namespace ATV::cpu::internal
