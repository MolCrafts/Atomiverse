/// @file cpu/io/molecular_data.h
/// @brief Loader for sectioned molecular data files (`Atoms`, `Bonds`, …).
///
/// Self-contained C++ reader (does not go through molpy auto-detection).
/// Emits a fully populated `cpu::Frame`: positions, masses, force-field types
/// (`kAtom_type`, the Atoms type column), optional partial charges and
/// velocities, bonds/angles/dihedrals/impropers, orthogonal box, and
/// `build_special_list()` 1-2/1-3/1-4 partners. A data file carries no
/// element, so the returned Frame has NO species column
/// (`kAtom_atomic_number`): Z is never guessed from a mass. Add it
/// explicitly (`insert_field(AtomFieldId::atomic_number)` and fill it) before
/// mounting a consumer that needs species.
///
/// Supported Atoms layouts (auto-detected from the first Atoms data row;
/// optional trailing `ix iy iz` image flags are read into `kAtom_image`):
/// - **full**: `id mol-id type q x y z` — writes `kAtom_charge` [e]
/// - **molecular**: `id mol-id type x y z` — charges left at zero
///
/// `* Type Labels` and `* Coeffs` sections are skipped on purpose: numeric
/// type ids in the rows are authoritative, and parameters come from the
/// force-field components (e.g. `load_forcefield_coeffs`), never from the data
/// file. Any other unknown section, a triclinic tilt, or a section with more
/// or fewer rows than the header declares throws.
///
/// Indices in the returned Frame are 0-indexed (the files are 1-indexed).
#pragma once

#include <string>
#include <string_view>

namespace ATV {
namespace cpu {

class Frame;

/// @brief Read a molecular data file with full or molecular `Atoms` rows.
///
/// @param path Filesystem path to the data file.
/// @return A populated `cpu::Frame` with topology and (for full) charges.
/// @throws std::runtime_error if the file cannot be opened, the header is
///         inconsistent, a section is unsupported, or a row is malformed.
Frame load_molecular_data(const std::string& path);

/// Explicit source-unit declaration for files without unit metadata. A
/// conflicting declaration in the file is rejected; numbers are unchanged.
Frame load_molecular_data(const std::string& path,
                          std::string_view source_profile);

} // namespace cpu
} // namespace ATV
