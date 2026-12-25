#pragma once
#include <array>
#include <vector>

namespace ATV::cpu::vib::internal {
/// Mass-weighted translations followed by principal-axis rotations.
struct RigidBasis {
    /// @brief Classify a rotor and assemble its independent rigid columns.
    /// @param mass Atomic masses in amu.
    /// @param r0 Atom-major Cartesian coordinates in Å.
    RigidBasis(const std::vector<double>& mass, const std::vector<double>& r0);
    std::array<std::vector<double>, 6> columns;
    int rank;
};
} // namespace ATV::cpu::vib::internal
