/// @file src/cpu/semiempirical/dftb2_scf.h
/// @brief The parts that the one DFTB2 charge loop joins: terms, orbitals and iterated variables.
///
/// Every Hamiltonian runs the same loop: potential, orbitals, populations, residual, mix.
/// - A new interaction is a new `ScfTerm` in its own header `dftb2_term_<name>.h`.
/// - A new orbital space is a new `ScfOrbitals`.
/// - A loop that iterates more than the populations of the sites is a new `ScfVariables`.
///
/// Energies are in eV, lengths in Å and populations in electrons.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Maps each orbital to its atom, charge site and spin site.
struct ScfBasis
{
    std::vector<int> first;       ///< First orbital of each atom, then the orbital count.
    std::vector<int> charge_site; ///< Of each orbital.
    std::vector<int> spin_site;   ///< Of each orbital. Empty for a closed shell.
    std::vector<int> site_atom;   ///< Atom of each charge site.
    std::vector<double> valence;  ///< Reference population of each charge site.
    int spins = 0;                ///< Number of spin sites.

    [[nodiscard]] int atoms() const { return static_cast<int>(first.size()) - 1; }
    [[nodiscard]] int orbitals() const { return first.back(); }
    [[nodiscard]] int charges() const { return static_cast<int>(valence.size()); }
};

/// Site populations that a term reads.
struct ScfPopulations
{
    std::span<const double> charge; ///< Excess electrons of each charge site.
    std::span<const double> spin;   ///< Alpha minus beta electrons of each spin site.
};

/// dE/dn of each orbital. A closed shell has no beta part.
struct ScfPotential
{
    std::span<double> alpha, beta;
};

/// Explicit derivatives that a term adds after the loop.
struct ScfGradient
{
    std::array<std::vector<AccReal>, 3>* force = nullptr; ///< -dE/dR.
    double* strain = nullptr;                             ///< dE/de in the order xx, yy, zz, xy, xz, yz.
};

/// One interaction of the energy functional.
///
/// The derivative through the overlap follows from `add_potential` and
/// `add_overlap_gradient`, so `add_gradient` holds only the explicit
/// dependence on the positions and the cell.
class ScfTerm
{
  public:
    ScfTerm() = default;
    ScfTerm(const ScfTerm&) = delete;
    ScfTerm& operator=(const ScfTerm&) = delete;
    virtual ~ScfTerm() = default;

    virtual void add_potential(const ScfPopulations& /*in*/, const ScfPotential& /*v*/) {}
    /// A potential that is not diagonal in the orbitals of an atom.
    virtual void add_hamiltonian(const linalg::RealMatrix& /*overlap*/, linalg::RealMatrix& /*h*/) const {}
    /// Its dE/dS at the density @p p.
    virtual void add_overlap_gradient(const linalg::RealMatrix& /*p*/, linalg::RealMatrix& /*m*/) const {}
    /// For a spin-dependent Mulliken block, add {T_beta, X}/2 with X = S or P_beta.
    virtual void add_beta_shift(const linalg::RealMatrix& /*x*/, linalg::RealMatrix& /*target*/) const {}
    /// For two spins, add both contributions to dE/dS before the densities are combined.
    virtual void add_spin_overlap_gradient(const linalg::RealMatrix& /*alpha*/, const linalg::RealMatrix& /*beta*/,
                                           linalg::RealMatrix& /*m*/) const
    {
    }
    [[nodiscard]] virtual double energy(const ScfPopulations& in) = 0;
    virtual void add_gradient(const ScfPopulations& /*in*/, const ScfGradient& /*out*/) const {}
};
using ScfTerms = std::span<ScfTerm* const>;

/// Eigenstates and density of one orbital space at fixed geometry.
class ScfOrbitals
{
  public:
    /// Row-major values of one pair of atoms with up to nine orbitals each.
    using Block = std::array<double, 81>;

    ScfOrbitals() = default;
    ScfOrbitals(const ScfOrbitals&) = delete;
    ScfOrbitals& operator=(const ScfOrbitals&) = delete;
    virtual ~ScfOrbitals() = default;

    /// Diagonalize H0 plus the potential, fill the levels and build the density.
    virtual void solve(const ScfPotential& v, ScfTerms terms) = 0;
    /// Mulliken population of each orbital.
    virtual void populations(std::vector<double>& alpha, std::vector<double>& beta) = 0;
    /// Replace the trial charges before they are mixed.
    virtual void screen(std::span<const double> /*in*/, std::span<double> /*out*/) {}
    /// Tr(P H0).
    [[nodiscard]] virtual double core_energy() const = 0;
    /// Sum of the occupied levels.
    [[nodiscard]] virtual double band_energy() const = 0;

    /// Fold both spins into the total density P and M = dE/dS. Consumes H0 and S.
    virtual void prepare_gradient(const ScfPotential& v, ScfTerms terms) = 0;
    /// P and M between two atoms, the second one in the cell @p image.
    virtual void project(const std::array<int, 3>& image, int ia, int ib, int na, int nb, Block& p, Block& m) = 0;
    /// Called after the last `project`.
    virtual void finish_gradient() const {}
};

/// The vector that the loop iterates.
class ScfVariables
{
  public:
    ScfVariables() = default;
    ScfVariables(const ScfVariables&) = delete;
    ScfVariables& operator=(const ScfVariables&) = delete;
    virtual ~ScfVariables() = default;

    /// Populations of the present iterate.
    [[nodiscard]] virtual ScfPopulations populations() const = 0;
    /// Read the output of the density and return the largest change.
    virtual double measure(ScfOrbitals& orbitals) = 0;
    /// Make the output the final iterate.
    virtual void accept() = 0;
    virtual void mix(ScfOrbitals& orbitals) = 0;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
