/// @file cpu/frame/molpy_exchange.h
/// @brief cpu::from_molpy / cpu::to_molpy -- molpy.Frame <-> cpu::Frame.
///
/// `molpy.Frame` is the canonical exchange layer; `cpu::Frame` is the CPU
/// backend's execution frame. The materializer belongs to the CPU `frame/`
/// pillar and runs once per `run()` -- never inside a step loop.
///
/// `from_molpy()` accepts only the canonical
/// atoms/bonds/angles/dihedrals/impropers blocks and their declared columns.
/// Unknown blocks/columns, wrong dtypes, and inconsistent row counts fail
/// immediately. Required fields (positions) fail with a named exception;
/// optional state defaults to zero/empty, except the two identity columns,
/// which are left OUT of the Frame when the source does not carry them.
/// An absent v, f, mass, charge, image or tag column is marked
/// `Block::unset`, and stays off the source Frame until the run writes it.
/// `to_molpy()` pushes mutable atom state, the simulation box, and every
/// serializable exact-dtype metadata entry back into the same molpy.Frame.
/// The box is in the write-back set because a barostat or a cell relaxation
/// makes the cell an *output* of the run, not just an input.
///
/// @see cpu::Frame for the CPU execution frame
/// @see molpy_cxx/bridge.h (molpy molcxx) for the molpy CXX FFI bridge
#pragma once

#include <array>
#include <span>
#include <string_view>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/molpy.hpp"

namespace ATV {
namespace cpu {

/// @brief Materialize a molpy.Frame into a new cpu::Frame.
///
/// Reads the `atoms` block (`x, y, z, vx, vy, vz, fx, fy, fz, mass,
/// atomic_number, type_id, tag, charge`, plus per-axis image columns
/// `ix, iy, iz`), the `bonds`, `angles`, `dihedrals` and `impropers`
/// topology blocks, and the simulation box.
///
/// The required fields are the atom positions (`x`, `y`, `z`); their absence
/// throws `std::runtime_error` naming the missing field. The two per-atom
/// identity columns carry one meaning each:
///
/// - `atomic_number` (u64, Z 0..118, 0 = wildcard) → `kAtom_atomic_number`,
///   the chemical species every element lookup reads;
/// - `type_id` (u64, the convention bonds/angles `type_id` already use) →
///   `kAtom_type`, the force-field type index every per-type table reads.
///
/// Either may be absent (a coarse-grained frame has no species, a QM
/// geometry no force-field types). An absent one is removed from the
/// returned Frame — not zero-filled — so the consumer that needs it throws
/// with a how-to (`atom_field_how_to`). Every other field is optional and
/// defaults to zero / empty when absent. The String columns `type`
/// (force-field label) and `element` (symbol) are accepted so that a frame
/// written by a molpy tool still validates, but they are not imported: a
/// symbol becomes Z only through molpy's explicit
/// `Element::fill_atomic_numbers`.
///
/// @param src molpy.Frame to read (introspected by block/column name).
/// @param elsewhere Further blocks that the caller reads itself; any other
///                  unknown block is refused.
/// @return Newly constructed cpu::Frame with all available fields filled.
/// @throws std::runtime_error if a required field is missing, or a column
/// has another dtype than this boundary reads (named by molpy).
Frame from_molpy(const molrs::FrameRef& src,
                 std::span<const std::string_view> elsewhere = {});

/// Unit-aware import: requires source units and prepares a private copy in
/// target_profile. Export to the original Frame restores its original units.
Frame from_molpy(const molrs::FrameRef& src, std::string_view target_profile);

/// @brief Import a run frame, converting annotated input to the run units.
/// @param src Input frame. Unannotated values use run units.
/// @param target_profile Run unit style.
/// @param elsewhere Blocks handled by another importer.
/// @param reflecting Axes with a registered wall that may be nonperiodic.
/// @return Private execution frame in run units.
Frame from_molpy_for_run(const molrs::FrameRef& src,
                         std::string_view target_profile,
                         std::span<const std::string_view> elsewhere = {},
                         std::array<bool, 3> reflecting = {});

/// @brief Export a cpu::Frame into an existing molpy.Frame.
///
/// Round-trip field contract (arch-refactor-06-frame; the golden test in
/// tests/cpu/test_molpy_exchange.cpp asserts both directions):
///
/// | field | from_molpy (molpy→cpu) | to_molpy (cpu→molpy) |
/// |---|---|---|
/// | x/y/z [Å]              | required (throws)       | written |
/// | vx/vy/vz, fx/fy/fz     | optional (zero default) | written unless unset |
/// | charge [e]             | optional (zero default) | written unless unset |
/// | image (ix/iy/iz)       | optional (i32)          | written unless unset |
/// | tag                    | optional (i32→TagInt)   | written unless unset (checked i32 narrowing; overflow throws, no silent truncation) |
/// | atomic_number (Z)      | optional (u64 → `kAtom_atomic_number`; absent ⇒ column removed) | NOT written (per-run immutable input) |
/// | type_id (FF type)      | optional (u64 → `kAtom_type`; absent ⇒ column removed) | NOT written (per-run immutable input) |
/// | type, element          | allow-listed, not imported | NOT written |
/// | mass [amu]             | optional                | NOT written (per-run immutable input) |
/// | bonds/angles/dihedrals/impropers | optional → per-atom | NOT written (per-run static) |
/// | box                    | optional                | written (row-major H; a zero-volume cell is skipped) |
/// | typed metadata         | read (all 19 molpy dtypes) | written (all serializable entries) |
///
/// image evolves during MD (unwrapped-coordinate reconstruction) and tag
/// is the identity anchor after multi-rank migration — both round-trip.
/// The box is an output too: a barostat or cell relaxation rewrites the
/// cell, so it crosses back in molpy' row-major order (`h[i*3+j]` ↔
/// `cell(i, j)`), symmetric with the read side. The one exception is a
/// cell with no volume (`box.volume() <= 0`, i.e. `|det H| == 0` — what a
/// default-constructed `Box` has): it is skipped, because molpy rejects a
/// singular cell matrix and a frame that never carried a box must not
/// acquire one from the export.
/// Metadata is part of the Frame boundary itself.  Energy, kinetic energy,
/// conserved energy, step, and the two six-component stress tensors retain
/// their exact typed values in `Frame::meta`; there is no string side channel
/// and no synthetic one-row scalar/stress block.
///
/// @param src cpu::Frame whose state is exported.
/// @param dst molpy.Frame to update in place (must be the same frame that
///            was materialized, or any frame with a compatible atom count).
/// @throws std::runtime_error when an atom tag does not fit i32.
void to_molpy(const Frame& src, molrs::FrameRef& dst,
              bool restore_original_units = true);

} // namespace cpu
} // namespace ATV
