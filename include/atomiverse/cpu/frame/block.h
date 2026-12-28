/// @file cpu/frame/block.h
/// @brief Owning CPU Block: deterministic mapping from column key to Column.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/frame/column.h"

namespace ATV {
namespace cpu {

class Frame;

class Block {
  public:
    using Columns = std::map<std::string, Column, std::less<>>;

    explicit Block(int rows = 0) : rows_(rows) {}
    Block(const Block& other);
    Block& operator=(const Block& other);
    Block(Block&& other) noexcept;
    Block& operator=(Block&& other) noexcept;

    int rows() const noexcept { return rows_; }
    std::uint64_t generation() const noexcept { return generation_; }

    bool contains(std::string_view key) const noexcept {
        note_resolution_();
        return columns_.find(key) != columns_.end();
    }

    /// Insert one canonical or runtime column.  Runtime columns use the same
    /// Column representation and structural paths as schema columns.
    void insert(std::string key, ColumnSpec spec);
    void erase(std::string_view key);

    /// @brief Declare that the source had no column `key`: its zeros stand
    ///        for "not given". Mutable `span` access ends that state, so
    ///        read such a column through a const Frame.
    /// @param key Column key; must exist.
    void mark_unset(std::string_view key);
    /// @return `Column::unset` of column `key`; throws when it is missing.
    bool unset(std::string_view key) const;

    /// Reallocate every column to exactly new_rows, preserving the common
    /// prefix.  Every resolved Span/ColumnRef becomes stale.
    void set_rows(int new_rows);

    /// Change one column's row width, preserving each row prefix.
    void restride(std::string_view key, int new_cols);

    /// Copy all columns tagged kColMigrate from src to dst.
    void copy_row(int dst, int src);

    /// @brief Copy row `src` of `source` into row `dst` of this Block.
    ///
    /// The cross-Block sibling of `copy_row`, carrying the same
    /// `kColMigrate` set: whatever an atom IS travels with the row. Used to
    /// move a whole atom between two structurally identical Blocks — a
    /// Monte Carlo trial patch and the main Frame — without a serializer
    /// round trip through bytes.
    ///
    /// Every `kColMigrate` column of THIS Block must exist in `source` at
    /// the same dtype and stride — a missing column or a divergent width
    /// throws rather than truncating. `Frame::clone_structure` produces
    /// exactly that, in both directions.
    /// @param source Block to read from.
    /// @param dst Destination row in this Block.
    /// @param src Source row in `source`.
    /// @throws std::out_of_range if either row is outside its Block.
    /// @throws column_error if the two Blocks are not structurally equal
    ///         over the `kColMigrate` set.
    void copy_row_from(const Block& source, int dst, int src);

    std::size_t memory_bytes() const noexcept;
    Block clone_structure(int rows) const;

    template <typename T>
    Span<T> span(const ColKey<T>& key) {
        static_assert(!std::is_const_v<T>);
        note_resolution_();
        using U = std::remove_const_t<T>;
        auto it = columns_.find(key.key);
        if (it == columns_.end())
            throw missing_column_(key.key);
        Column& col = it->second;
        if (key.wire_id != kDynamicFieldId && col.wire_id() != key.wire_id)
            throw column_error("Frame column wire-id mismatch for '"
                               + std::string(key.key) + "'");
        if (col.dtype() != key.dtype || !dtype_matches_<U>(key.dtype))
            throw column_error("Frame column dtype mismatch for '"
                               + std::string(key.key) + "'");
        col.set_unset(false);
        return Span<T>{static_cast<T*>(col.data()), col.cols(), &generation_,
                       generation_};
    }

    template <typename T>
    Span<const T> span(const ColKey<T>& key) const {
        note_resolution_();
        auto it = columns_.find(key.key);
        if (it == columns_.end())
            throw missing_column_(key.key);
        const Column& col = it->second;
        if (key.wire_id != kDynamicFieldId && col.wire_id() != key.wire_id)
            throw column_error("Frame column wire-id mismatch for '"
                               + std::string(key.key) + "'");
        if (col.dtype() != key.dtype || !dtype_matches_<T>(key.dtype))
            throw column_error("Frame column dtype mismatch for '"
                               + std::string(key.key) + "'");
        return Span<const T>{static_cast<const T*>(col.data()), col.cols(),
                             &generation_, generation_};
    }

    /// Resolve a deterministic descriptor vector.  Allocation occurs while a
    /// structural plan is built/rebuilt, never per row.
    std::vector<ColumnRef> resolve_columns(unsigned required_flags = 0);
    std::vector<ColumnRef> resolve_columns(unsigned required_flags = 0) const;

    /// @brief Resolve one declared field.
    ///
    /// The flag overloads above answer "which columns claim to belong on
    /// wire X" — a property of the Frame, which is what migration carries.
    /// This answers "give me the column this component asked for", and the
    /// caller decides which declarations belong on the pass it is building.
    /// The two selectors are for two different questions and neither is a
    /// generalisation of the other.
    ///
    /// `check_ghosts` has already run at build(), so a declared field being
    /// absent here is an engine bug, not user error, and throws as such.
    /// @param field The declaration to resolve.
    /// @return ColumnRef for that column.
    /// @throws column_error if the field is not in this Block.
    ColumnRef resolve_column(const GhostField& field);
    ColumnRef resolve_column(const GhostField& field) const;

    const Columns& columns() const noexcept { return columns_; }

  private:
    friend class Frame;
    /// @brief The error for a column this Block does not hold; names the
    ///        how-to for an identity column a source left out
    ///        (`atom_field_how_to`).
    static column_error missing_column_(const char* key) {
        std::string what =
            "Frame block has no column '" + std::string(key) + "'";
        if (const char* how = atom_field_how_to(key))
            what += ": " + std::string(how);
        return column_error(what);
    }

    template <typename T>
    static bool dtype_matches_(ColDType dtype) noexcept {
        // Precision/ID roles may share one C++ representation in a configured
        // build (StorageReal == AccReal in double mode; TagInt == int in
        // smallbig mode).  The key's explicit semantic dtype above
        // disambiguates the role; this check only proves that T is the native
        // representation selected for that role.
        using U = std::remove_const_t<T>;
        switch (dtype) {
        case ColDType::Storage:
            return std::is_same_v<U, StorageReal>;
        case ColDType::Acc:
            return std::is_same_v<U, AccReal>;
        case ColDType::Tag:
            return std::is_same_v<U, TagInt>;
        case ColDType::Int:
            return std::is_same_v<U, int>;
        case ColDType::Image:
            return std::is_same_v<U, ImageInt>;
        }
        return false;
    }

    void bump_generation_() noexcept { ++generation_; }
    void note_resolution_() const noexcept { resolution_state_->note(); }
    void bind_resolution_state_(
        const std::shared_ptr<ResolutionState>& state) const noexcept {
        resolution_state_ = state;
    }

    Columns columns_;
    int rows_ = 0;
    std::uint64_t generation_ = 1;
    mutable std::shared_ptr<ResolutionState> resolution_state_ =
        std::make_shared<ResolutionState>();
};

using BlockMap = std::map<std::string, Block, std::less<>>;

} // namespace cpu
} // namespace ATV
