#pragma once

#include "atomiverse/core/quantity.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace ATV::cpu
{
/// @brief Restrained electrostatic potential fits on one molecule.
class RESPCharges
{
  public:
    /// @brief Set the hyperbolic restraint with fixed width 0.1 e.
    /// @param qwt Nonnegative first-stage restraint weight in atomic units (zero for ordinary ESP).
    /// @param ihfree Exempt hydrogen atoms from the restraint.
    explicit RESPCharges(double qwt = 0.0005, bool ihfree = true);

    /// @brief Fit supplied samples with one exact total-charge constraint.
    /// @param values Potentials in Frame units (Hartree/e if unannotated).
    /// @param grid Probe coordinates in Frame units (Å if unannotated).
    /// @param frame Atomic positions and atomic numbers in site order.
    /// @param q_tot Molecular charge in Frame charge units.
    /// @param potential_unit Optional override for the samples.
    /// @param grid_unit Optional override for the probes.
    /// @return Charges in Frame order and Frame charge units.
    /// @throws std::invalid_argument for invalid samples, geometry or species.
    /// @throws std::runtime_error for singular or unconverged restrained fits.
    [[nodiscard]] std::vector<double> fit_potential(const std::vector<double>& values,
                                                    const std::vector<std::array<double, 3>>& grid, const Frame& frame,
                                                    double q_tot, std::optional<units::Unit> potential_unit = {},
                                                    std::optional<units::Unit> grid_unit = {}) const;

    /// @brief Stage one group in atom order. Zero is independent and equal positive labels tie charges.
    static constexpr ColKey<int> group_1{"resp", "group_1", kDynamicFieldId, ColDType::Int};
    /// @brief Stage one freeze flag. Zero lets the charge vary and one fixes it at atoms.charge.
    static constexpr ColKey<int> frozen_1{"resp", "frozen_1", kDynamicFieldId, ColDType::Int};
    /// @brief Stage two group in atom order. Zero is independent and equal positive labels tie charges.
    static constexpr ColKey<int> group_2{"resp", "group_2", kDynamicFieldId, ColDType::Int};
    /// @brief Stage two freeze flag. Zero lets the charge vary and one fixes it at the first fit rounded to six
    /// decimal places in e.
    static constexpr ColKey<int> frozen_2{"resp", "frozen_2", kDynamicFieldId, ColDType::Int};

    /// @brief Fit two sets of constraints, rounding only the interstage seed to six decimals in e.
    /// A positive weight up to and including 1e-11 in either stage applies only the harmonic restraint
    /// centered on that stage's starting charges. Zero removes the restraint.
    /// @param values Potentials in Frame units (Hartree/e if unannotated).
    /// @param grid Probe coordinates in Frame units (Å if unannotated).
    /// @param frame One molecule with a resp block in atom order. Supply atoms.charge for stage-one freezes.
    /// @param q_tot Molecular charge in Frame charge units.
    /// @param second_qwt Nonnegative second restraint weight in atomic units.
    /// @param potential_unit Optional override for the samples.
    /// @param grid_unit Optional override for the probes.
    /// @return Both unrounded charge vectors in Frame order and Frame charge units.
    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>> fit_two_stage(
        const std::vector<double>& values, const std::vector<std::array<double, 3>>& grid, const Frame& frame,
        double q_tot, double second_qwt = .001, std::optional<units::Unit> potential_unit = {},
        std::optional<units::Unit> grid_unit = {}) const;

  private:
    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>> fit(
        const std::vector<double>& values, const std::vector<std::array<double, 3>>& grid, const Frame& frame,
        double q_tot, std::optional<double> second_qwt, std::optional<units::Unit> potential_unit,
        std::optional<units::Unit> grid_unit) const;

    double qwt_;
    bool ihfree_;
};
} // namespace ATV::cpu
