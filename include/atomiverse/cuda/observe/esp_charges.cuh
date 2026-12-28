#pragma once
#include "atomiverse/core/quantity.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <optional>
#include <vector>
namespace ATV::cuda
{
namespace scf
{
class RHF;
}
/// @brief CUDA Merz–Kollman constrained ESP charges.
class MKCharges
{
  public:
    /// @brief vdW shell scale factors (dimensionless); the literature MK
    ///        set 1.4/1.6/1.8/2.0 by default.
    std::vector<double> shell_scales{1.4, 1.6, 1.8, 2.0};

    /// @brief Target surface point density [points/Å²] per shell.
    double density_per_ang2 = 1.0;

    /// @brief Generate the MK sampling grid for a geometry.
    /// @param frame Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Grid points in Frame length units, in the documented deterministic order.
    /// @throws std::invalid_argument for an element without a Bondi radius.
    std::vector<std::array<double, 3>> grid(const cpu::Frame& frame) const;

    /// @brief Run restricted HF and fit its resident density before release.
    ///
    /// The orbital gradient norm must also converge to 1e-11 or below.
    /// After success, method.energy() [Hartree] and method.iterations() describe
    /// this fit. The fit clears prior Löwdin populations and the RHF reference.
    /// method.result_handle() throws even if you enabled set_lowdin().
    /// Run method.run(frame) separately to retain a reference, or call
    /// method.set_lowdin() and method.calc_energy(frame) to retain populations as well.
    /// @param method RHF method with basis, molecular charge [e] and convergence settings.
    /// @param frame Geometry in Frame units with atomic numbers.
    /// @return Charges in Frame order and charge units.
    std::vector<double> fit(scf::RHF& method, const cpu::Frame& frame) const;

    /// @brief Fit supplied potentials on device without running RHF.
    /// @param V Samples in potential_unit (one per probe).
    /// @param points Probe coordinates in grid_unit.
    /// @param frame Charge sites in Frame length units.
    /// @param total Net charge in Frame charge units.
    /// @param potential_unit Defaults to Frame potential or Hartree/e if unannotated.
    /// @param grid_unit Defaults to Frame length or Å if unannotated.
    /// @return Charges in Frame order and charge units.
    std::vector<double> fit_potential(const std::vector<double>& V, const std::vector<std::array<double, 3>>& points,
                                      const cpu::Frame& frame, double total,
                                      std::optional<units::Unit> potential_unit = {},
                                      std::optional<units::Unit> grid_unit = {}) const;
};
/// @brief CUDA CHELPG constrained ESP charges.
class ChelpgCharges
{
  public:
    /// @brief Cubic grid spacing [Å]; 0.3 Å per Breneman-Wiberg.
    double spacing_ang = 0.3;

    /// @brief Band width beyond the vdW surface [Å]; 2.8 Å per
    ///        Breneman-Wiberg (also the bounding-box padding).
    double band_ang = 2.8;

    /// @brief Generate the CHELPG sampling grid for a geometry.
    /// @param frame Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Grid points in Frame length units, in the documented deterministic order.
    /// @throws std::invalid_argument for an element without a Bondi radius.
    /// @throws std::invalid_argument for an empty geometry, nonpositive spacing,
    ///         negative padding or nonfinite grid parameters.
    std::vector<std::array<double, 3>> grid(const cpu::Frame& frame) const;

    /// @brief Run restricted HF and fit its resident density before release.
    ///
    /// The orbital gradient norm must also converge to 1e-11 or below.
    /// After success, method.energy() [Hartree] and method.iterations() describe
    /// this fit. The fit clears prior Löwdin populations and the RHF reference.
    /// method.result_handle() throws even if you enabled set_lowdin().
    /// Run method.run(frame) separately to retain a reference, or call
    /// method.set_lowdin() and method.calc_energy(frame) to retain populations as well.
    /// @param method RHF method with basis, molecular charge [e] and convergence settings.
    /// @param frame Geometry in Frame units with atomic numbers.
    /// @return Charges in Frame order and charge units.
    std::vector<double> fit(scf::RHF& method, const cpu::Frame& frame) const;

    /// @brief Fit supplied potentials on device without running RHF.
    /// @param V Samples in potential_unit (one per probe).
    /// @param points Probe coordinates in grid_unit.
    /// @param frame Charge sites in Frame length units.
    /// @param total Net charge in Frame charge units.
    /// @param potential_unit Defaults to Frame potential or Hartree/e if unannotated.
    /// @param grid_unit Defaults to Frame length or Å if unannotated.
    /// @return Charges in Frame order and charge units.
    std::vector<double> fit_potential(const std::vector<double>& V, const std::vector<std::array<double, 3>>& points,
                                      const cpu::Frame& frame, double total,
                                      std::optional<units::Unit> potential_unit = {},
                                      std::optional<units::Unit> grid_unit = {}) const;
};
} // namespace ATV::cuda
