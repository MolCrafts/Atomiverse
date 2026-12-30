/// @file cpu/gpw/gaussian_basis.h
/// @brief GaussianBasis — contracted Gaussian AO basis, constructed by
///        (`molrs::Element`, name) lookup into the in-tree static tables
///        (basis_data/gpw_tables.h). No file or string parsing anywhere.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/molpy.hpp"

namespace ATV::cpu::gpw
{

/// @brief One contraction "set" of a Gaussian basis (shared exponents).
///
/// A set groups all angular momenta from `lmin` to `lmax` that share the same
/// `exps`. The contraction matrix has one row per exponent and one column per
/// contracted shell, columns ordered by angular momentum then shell index
/// (s-shells first, then p, then d, ...).
struct GaussianBasisSet
{
    static constexpr int kMaxL = 6; ///< Highest angular momentum in the harmonic table.

    int n = 0;                ///< principal quantum number label.
    int lmin = 0;             ///< lowest angular momentum in the set.
    int lmax = 0;             ///< highest angular momentum in the set.
    std::vector<double> exps; ///< Gaussian exponents (nexp).
    std::vector<int> nshell;  ///< contracted shells per l, indexed [l - lmin].
    int ncoef = 0;            ///< number of contraction columns = sum(nshell).
    std::vector<double> coef; ///< nexp*ncoef contraction matrix, row-major.

    /// @brief Number of primitive Gaussian exponents in this set.
    [[nodiscard]] int nexp() const { return static_cast<int>(exps.size()); }

    /// @brief Contraction coefficient for exponent `iexp`, column `icol`.
    [[nodiscard]] double coef_at(int iexp, int icol) const
    {
        return coef[static_cast<std::size_t>(iexp) * ncoef + icol];
    }

    /// @brief Number of contracted shells for angular momentum `l`.
    [[nodiscard]] int nshell_l(int l) const { return nshell[static_cast<std::size_t>(l - lmin)]; }
};

/// @brief A complete contracted Gaussian basis for one element/name.
struct GaussianBasis
{
    molrs::Element element;             ///< chemical element (molpy enum, Z = value).
    std::string name;                   ///< basis name, e.g. "DZVP-MOLOPT-GTH".
    std::vector<GaussianBasisSet> sets; ///< contraction sets.

    /// @brief Construct an explicitly supplied basis without a lookup.
    /// @param species      Chemical element owning every supplied contraction set.
    /// @param label        Identifier for the supplied basis.
    /// @param contractions Complete contraction-set payload.
    GaussianBasis(molrs::Element species, std::string label, std::vector<GaussianBasisSet> contractions)
        : element(species), name(std::move(label)), sets(std::move(contractions))
    {
    }

    /// @brief Look up a published basis set from the in-tree table.
    ///
    /// Provenance: MOLOPT — VandeVondele & Hutter, JCP 127, 114105 (2007); the
    /// GTH-PADE bases. Throws std::runtime_error naming the supported entries
    /// when (element, name) is not in the table — no fallback.
    /// @param species Chemical element (e.g. `molrs::Element::O`).
    /// @param label   Basis name (e.g. "DZVP-MOLOPT-SR-GTH").
    GaussianBasis(molrs::Element species, std::string_view label);
};

} // namespace ATV::cpu::gpw
