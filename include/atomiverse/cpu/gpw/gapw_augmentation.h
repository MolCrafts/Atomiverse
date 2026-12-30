/// @file cpu/gpw/gapw_augmentation.h
/// @brief Frozen one-center Gaussian augmentation.
#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu
{
class Frame;
namespace gpw
{
namespace internal
{
struct GapwLocal;
}
/// @brief Per-species one-center basis and charge profiles in atomic units.
struct GapwKind
{
    int atomic_number;                          ///< Species Z.
    std::vector<std::pair<int, double>> shells; ///< Ordered (l, exponent in bohr^-2) primitives.
    double core_charge;                         ///< Positive nuclear charge magnitude in electrons.
    double core_exponent;                       ///< Core Gaussian exponent in bohr^-2.
    double compensation_exponent;               ///< Hard compensation exponent in bohr^-2.
    int compensation_lmax;                      ///< Highest compensated multipole.
};

/// @brief One center's electronic populations and local Hartree decomposition.
struct GapwCenter
{
    double hard = 0;     ///< Hard population in electrons.
    double soft = 0;     ///< Soft population in electrons.
    double monopole = 0; ///< Analytic hard minus soft electronic charge in electrons.
    double e_h = 0;      ///< Hard electronic term in Ha.
    double e_z = 0;      ///< Core term in Ha.
    double e_s = 0;      ///< Soft electronic term in Ha, subtracted.
    double e_0 = 0;      ///< Compensation term in Ha, subtracted.
};

/// @brief Local contribution to evaluate on the frozen projection.
enum class GapwTerm
{
    hartree, ///< Electrostatic energy with core and compensation.
    pbe_xc   ///< Restricted electronic PBE energy and primitive potentials.
};

/// @brief One center's unsigned PBE branches in atomic units.
/// Potential entries are lower triangles in row order, with no off-diagonal factor.
struct GapwXcCenter
{
    double e_h = 0;          ///< Hard energy in Ha.
    double e_s = 0;          ///< Soft energy in Ha, subtracted.
    std::vector<double> v_h; ///< Hard symmetric primitive potential.
    std::vector<double> v_s; ///< Soft symmetric primitive potential, subtracted in the variation.
};

/// @brief Isolated GAPW local correction for frozen, spin-summed primitive density matrices.
/// The gapw block holds each lower triangle once, with zero-based indices and explicit atom tags.
class GapwAugmentation
{
  public:
    static constexpr ColKey<TagInt> tag{"gapw", "tag", kDynamicFieldId, ColDType::Tag};
    static constexpr ColKey<int> row{"gapw", "i", kDynamicFieldId, ColDType::Int};
    static constexpr ColKey<int> column{"gapw", "j", kDynamicFieldId, ColDType::Int};
    static constexpr ColKey<AccReal> hard{"gapw", "hard", kDynamicFieldId, ColDType::Acc};
    static constexpr ColKey<AccReal> soft{"gapw", "soft", kDynamicFieldId, ColDType::Acc};

    /// @brief Prepare the angular couplings and radial tables once per species.
    /// @param kinds One basis per distinct atomic number.
    /// @param radial_points Number of Gauss-Chebyshev nodes per center.
    /// @param term Local contribution. PBE uses a 302-point Lebedev rule.
    explicit GapwAugmentation(std::vector<GapwKind> kinds, int radial_points = 160, GapwTerm term = GapwTerm::hartree);

    /// @brief Evaluate the local correction independently of the smooth-grid energy.
    /// @param frame Atom tags, species and projected gapw densities in atomic units.
    /// @return Local energy in Ha. The frame receives energy in its own units.
    double calc_energy(Frame& frame);
    /// @brief Postprocess a frozen density without publishing energy.
    /// @param input Projected density in atomic units.
    /// @return Isolated correction in Ha.
    double calc_energy(const Frame& input);
    /// @return Last successful Hartree results in atom order, empty for PBE.
    [[nodiscard]] const std::vector<GapwCenter>& centers() const { return centers_; }
    /// @return Last successful PBE results in atom order, empty for Hartree.
    [[nodiscard]] const std::vector<GapwXcCenter>& xc_centers() const { return xc_centers_; }
    /// @return Selected one-center contribution.
    [[nodiscard]] GapwTerm term() const { return term_; }
    /// @return Species parameters in input order.
    [[nodiscard]] const std::vector<GapwKind>& kinds() const { return kinds_; }
    /// @return Number of radial quadrature points.
    [[nodiscard]] int radial_points() const { return radial_points_; }

  private:
    using Basis = internal::GapwLocal;
    std::vector<GapwKind> kinds_;
    int radial_points_;
    GapwTerm term_;
    std::vector<std::shared_ptr<const Basis>> bases_;
    std::vector<GapwCenter> centers_;
    std::vector<GapwXcCenter> xc_centers_;
};
} // namespace gpw
} // namespace ATV::cpu
