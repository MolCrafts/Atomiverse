#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu
{
/// @brief Measure shifted nonbonded solvation states in one half-list traversal.
/// Set atoms.group_mask to 1 for the neutral solute and 2 for solvent. Only
/// cross interactions change. Evaluate publishes forces at the selected source.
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
    std::vector<std::array<potentials::internal::BeutlerKernel, 2>> laws_;
    std::size_t source_ = 0;
    bool available_ = false;
    std::vector<std::array<double, 6>> results_;
    std::vector<double> scratch_;
    std::size_t stride_ = 0;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
