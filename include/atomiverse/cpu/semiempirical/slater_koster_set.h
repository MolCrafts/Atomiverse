/// @file cpu/semiempirical/slater_koster_set.h
#pragma once

#include <filesystem>
#include <memory>

namespace ATV::cpu::semiempirical
{
namespace basis_data
{
struct Dftb3obElement;
struct Dftb3obPair;
} // namespace basis_data

/// @brief Immutable molecular s/p Slater-Koster tables in atomic units.
///
/// Supply a complete subset of H, C, N and O. H uses s, the others s and p.
/// All ordered pairs need simple-format SKF grids and spline repulsion.
/// The tables are read once and shared by copies of the set.
class SlaterKosterSet
{
  public:
    /// @param directory Directory containing A-B.skf files, including B-A and both self pairs.
    /// @throws std::invalid_argument for incomplete or unsupported data.
    explicit SlaterKosterSet(const std::filesystem::path& directory);

    /// @param z Atomic number.
    /// @return On-site energies and atomic Hubbard parameter [Ha], occupations [e].
    [[nodiscard]] const basis_data::Dftb3obElement& element(int z) const;
    /// @param a Atomic number of the first centre.
    /// @param b Atomic number of the second centre.
    /// @return Directed grid and repulsive spline [Ha, Bohr].
    [[nodiscard]] const basis_data::Dftb3obPair& pair(int a, int b) const;

  private:
    struct Data;
    std::shared_ptr<const Data> data_;
};
} // namespace ATV::cpu::semiempirical
