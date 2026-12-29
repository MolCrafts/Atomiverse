#pragma once
#include <array>
#include <vector>

namespace ATV::cpu::vib::internal
{
/// Principal axes and rotational constants for the rotor classification.
struct Rotor
{
    Rotor(const std::vector<double>& mass, const std::vector<double>& r0);
    double mass_sum = 0.0;             // amu
    std::vector<double> coords;        // mass-centered, Bohr
    std::array<double, 9> axes{};      // columns in descending order of inertia
    std::array<double, 3> constants{}; // GHz, largest first
    int rank;                          // 3 atomic, 5 linear, 6 nonlinear
};

/// Mass-weighted translations followed by principal-axis rotations.
struct RigidBasis
{
    /// @brief Classify a rotor and assemble its independent rigid columns.
    /// @param mass Atomic masses in amu.
    /// @param r0 Atom-major Cartesian coordinates in Å.
    RigidBasis(const std::vector<double>& mass, const std::vector<double>& r0);
    std::array<std::vector<double>, 6> columns;
    int rank;
    double mass_sum;                   // amu
    std::array<double, 3> constants{}; // GHz
};
} // namespace ATV::cpu::vib::internal
