/// @brief Gaussian mixture bending free energy.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <array>
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Negative thermal log of a sum of area-weighted Gaussian densities.
/// The reference temperature is fixed. The force denominator uses a sine floor of 0.001.
class AngleGaussian final : public AnglePotential
{
  public:
    /// @brief Supply a temperature and a nonempty peak list per zero-based angle type.
    /// @param temperature Positive finite reference temperatures [run temperature].
    /// @param peaks Finite (area, width, center) triples [rad]. Area and width are positive,
    ///              with standard deviation equal to half the width.
    AngleGaussian(std::vector<double> temperature, std::vector<std::vector<std::array<double, 3>>> peaks);

    /// @brief Read the fixed temperature for each angle type.
    /// @return Reference temperatures [run temperature].
    [[nodiscard]] const auto& temperature() const noexcept { return temperature_; }
    /// @brief Read each mixture as supplied to the constructor.
    /// @return Original peak triples by angle type [rad].
    [[nodiscard]] const auto& peaks() const noexcept { return peaks_; }
    /// @brief Identify the bending term in driver profiles.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "gaussian_angle"; }
    /// @brief Declare the ghost fields needed to evaluate bends across domains.
    /// @return Positions and tags read on ghosts and forces returned to owners.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Bind thermal energies and reserve topology and force storage.
    /// @param ctx Build context with run units.
    void build(const BuildContext& ctx) override;
    /// @brief Invalidate the resolved angles.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Peak
    {
        double log_height, inverse_width, center;
    };
    struct Row
    {
        std::size_t begin, end;
        double tau;
    };
    std::vector<double> temperature_;
    std::vector<std::vector<std::array<double, 3>>> peaks_;
    std::vector<Peak> coefficients_;
    std::vector<Row> rows_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
