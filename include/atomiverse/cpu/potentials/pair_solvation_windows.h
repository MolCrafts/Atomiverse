#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{
/// @brief Measure shifted nonbonded solvation states in one half-list traversal.
/// Set atoms.group_mask to 1 for the neutral solute and 2 for solvent. Only
/// cross interactions change. Evaluate publishes forces at the selected source.
/// Each measurement requires all atoms on one rank. Domain-decomposed
/// frames and bonded topology are unsupported.
class PairSolvationWindows final : public Pair
{
  public:
    /// @brief Set uniform Beutler parameters and ordered target couplings.
    /// @param epsilon LJ well depth [energy].
    /// @param sigma LJ size [length].
    /// @param sigma_c Coulomb soft-core radius [length].
    /// @param cutoff Raw pair cutoff [length].
    /// @param targets Dimensionless (charge, LJ) appearance couplings in [0,1].
    /// @param alpha Positive dimensionless strengths in charge, LJ order.
    /// @param power Dimensionless softening powers >= 1 in charge, LJ order.
    PairSolvationWindows(double epsilon, double sigma, double sigma_c, double cutoff,
                         const std::vector<std::array<double, 2>>& targets, std::array<double, 2> alpha = {.5, .5},
                         std::array<double, 2> power = {2, 2});

    /// @brief Read the uniform LJ well depth.
    /// @return Epsilon [energy].
    [[nodiscard]] double epsilon() const { return lj_.eps4 / 4; }
    /// @brief Read the LJ size.
    /// @return Sigma [length].
    [[nodiscard]] double sigma() const { return std::sqrt(std::cbrt(lj_.sigma6)); }
    /// @brief Read the Coulomb soft-core radius.
    /// @return Sigma for the charge leg [length].
    [[nodiscard]] double sigma_c() const { return std::sqrt(std::cbrt(coul_.alpha_sigma6 / alpha_c_)); }
    /// @brief Read the soft-core strengths.
    /// @return Dimensionless strengths in charge, LJ order.
    [[nodiscard]] std::array<double, 2> alpha() const { return {alpha_c_, lj_.alpha_sigma6 / lj_.sigma6}; }
    /// @brief Read the softening exponents.
    /// @return Dimensionless powers in charge, LJ order.
    [[nodiscard]] std::array<double, 2> power() const { return {coul_.power, lj_.power}; }
    /// @brief Read the target couplings in result row order.
    /// @return Dimensionless (charge, LJ) pairs, including repeated targets.
    [[nodiscard]] std::vector<std::array<double, 2>> targets() const;

    /// @brief Select the target that supplies energy and forces to the Frame (initially zero).
    /// @param index Zero-based target index.
    void set_source(std::size_t index);
    /// @return Zero-based source index.
    [[nodiscard]] std::size_t source() const { return source_; }
    /// @brief Read the last successful measurement, one row per target.
    /// @return SS, WW, SW, total, charge and LJ partial derivatives [energy].
    [[nodiscard]] const std::vector<std::array<double, 6>>& results() const;

    [[nodiscard]] std::string name() const override { return "solvation/windows"; }
    [[nodiscard]] std::uint64_t force_revision() const override { return source_; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    void build(const BuildContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    potentials::internal::LJSoftCoefficients lj_;
    potentials::internal::CoulSoftCoefficients coul_;
    double alpha_c_;
    std::vector<std::array<potentials::internal::BeutlerKernel, 2>> laws_;
    std::size_t source_ = 0;
    bool available_ = false;
    std::vector<std::array<double, 6>> results_;
    std::vector<double> scratch_;
    std::size_t stride_ = 0;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
