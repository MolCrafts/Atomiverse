#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "molpy_exchange_detail.h"
#include <algorithm>

namespace ATV::cpu::internal {

namespace {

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
    for (int i = 0; i < n; ++i) {
        if (data[i] > max)
            throw std::runtime_error(
                "cpu::from_molpy: atoms." + std::string(key) + " row "
                + std::to_string(i) + " is " + std::to_string(data[i])
                + ", above the largest allowed value " + std::to_string(max));
        out[i] = static_cast<int>(data[i]);
    }
    return true;
}

} // namespace

void copy_atoms(const molrs::FrameRef& src, Frame& frame,
                const Columns& columns, FixedAtoms fixed, bool qm_mask,
                const AtomViews& views) {
    const int n = frame.nlocal();
    const auto count = static_cast<std::size_t>(n);

    // The two identity columns are optional here and travel only when the
    // source carries them: a coarse-grained frame has types and no species,
    // a QM geometry species and no types. An absent one is removed from the
    // Frame rather than zero-filled, so the consumer that needs it throws
    // with the how-to (`atom_field_how_to`) instead of reading a silent 0.
    // molpy converts element symbols only on request
    // (Element::fill_atomic_numbers); `element` alone is never read as Z.
    if (!copy_identity(src, columns, "atomic_number", 118,
                       frame.span(kAtom_atomic_number), n))
        frame.block("atoms").erase(kAtom_atomic_number.key);
    if (!copy_identity(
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
}

} // namespace ATV::cpu::internal
