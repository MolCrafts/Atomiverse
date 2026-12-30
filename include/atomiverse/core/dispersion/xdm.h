#pragma once
#include <array>
#include <vector>

namespace ATV::dispersion
{
/// @brief Caller-supplied neutral atom data in atomic units.
struct XDMReference
{
    int z{};         ///< Atomic number.
    double volume{}; ///< Free volume [Bohr³].
    double alpha{};  ///< Free polarizability [Bohr³].
    /// Cubics for r²ρ⁰ in ascending powers of q-i/N, q=r/(r+Z^(-1/3)).
    /// N uniform intervals, i=0,...,N-1. Radius is in Bohr.
    std::vector<std::array<double, 4>> spline;
};
} // namespace ATV::dispersion
