/// @file cpu/multiscale/internal/overlap_weights.h
/// @brief Mass partition and trilinear interpolation on a unit lattice.
#pragma once

#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::multiscale::internal
{

/// Each entry describes one site on a transverse plane, without summing over the plane.
struct AxialWeights
{
    std::array<double, 17> atom_mass{};                      ///< Lumped atom masses [unit atom mass].
    std::array<double, 17> test_weight{};                    ///< Drop in atomic fraction [1].
    std::array<double, 9> node_mass{};                       ///< Lumped node masses [unit atom mass].
    std::array<double, 8> solid_fraction{};                  ///< Solid share of each coarse layer [1].
    std::array<double, std::size_t{17} * 9> interpolation{}; ///< Linear weight [1] at x * 9 + i for node i at 2i.
};

/// @brief Partition mass and interpolate along x, including the two exterior half cells.
/// @param alpha Atomic fraction [1] in each of 16 consecutive unit slabs. Including
///              exterior values 1 and 0, each decrease must be at least 1e-5.
/// @return Per-site weights on the 17 atomic and nine coarse planes.
/// @throws std::invalid_argument For an invalid profile.
[[nodiscard]] AxialWeights axial_weights(std::span<const double> alpha);

/// Both grids run from x = 0 to 16 inclusive, with z varying fastest, then y.
/// The node spacing is two lattice units along each axis.
struct OverlapWeights
{
    std::vector<double> atom_mass;      ///< Lumped masses on 17 atomic planes [unit atom mass].
    std::vector<double> node_mass;      ///< Lumped masses on nine coarse planes [unit atom mass].
    std::vector<double> test_weight;    ///< Drop in atomic fraction at each atom [1].
    std::vector<double> interpolation;  ///< H [1], one contiguous row per atom, one column per node.
    std::vector<double> solid_fraction; ///< Solid share of each of the eight coarse layers [1].
};

/// @brief Partition unit mass between atoms and solid, periodic in y and z only.
/// @param alpha Atomic fraction [1] in each of 16 consecutive unit slabs. Including
///              exterior values 1 and 0, each decrease must be at least 1e-5.
/// @param ny Number of atoms along y, even and in [4, 24].
/// @param nz Number of atoms along z, even and in [4, 24].
/// @return Weights including the exterior half-cell contributions at both ends.
/// @throws std::invalid_argument For an invalid profile or transverse size.
[[nodiscard]] OverlapWeights overlap_weights(std::span<const double> alpha, int ny, int nz);

} // namespace ATV::cpu::multiscale::internal
