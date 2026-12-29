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
    /// @brief Choose the nested shells.
    /// @param shell_scales vdW shell scale factors (> 0, dimensionless). The
    ///        default is the literature MK set.
    /// @param density_per_ang2 Target surface density of each shell [points/Å²] (> 0).
    /// @throws std::invalid_argument when a value is out of range.
    explicit MKCharges(std::vector<double> shell_scales = {1.4, 1.6, 1.8, 2.0}, double density_per_ang2 = 1.0);

    /// @return vdW shell scale factors.
    [[nodiscard]] const std::vector<double>& shell_scales() const { return shell_scales_; }
    /// @return Target surface density of each shell [points/Å²].
    [[nodiscard]] double density_per_ang2() const { return density_per_ang2_; }

    /// @brief Generate the MK sampling grid for a geometry.
    /// @param frame Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Grid points in Frame length units, in the documented deterministic order.
    /// @throws std::invalid_argument for an element without a Bondi radius.
    [[nodiscard]] std::vector<std::array<double, 3>> grid(const cpu::Frame& frame) const;

    /// @brief Run restricted HF and fit its resident density before release.
    ///
    /// The orbital gradient norm must also converge to 1e-11 or below.
    /// After success, method.energy() [Hartree] and method.iterations() describe
    /// this fit. The fit clears prior Löwdin populations and the RHF reference.
    /// method.result_handle() throws even if you enabled set_lowdin().
    /// Run method.calc_energy(frame) separately to retain a reference, or call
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
    [[nodiscard]] std::vector<double> fit_potential(const std::vector<double>& V,
                                                    const std::vector<std::array<double, 3>>& points,
                                                    const cpu::Frame& frame, double total,
                                                    std::optional<units::Unit> potential_unit = {},
                                                    std::optional<units::Unit> grid_unit = {}) const;

  private:
    std::vector<double> shell_scales_;
    double density_per_ang2_;
};
/// @brief CUDA CHELPG constrained ESP charges.
class ChelpgCharges
{
  public:
    /// @brief Choose the cubic grid. The defaults are those of Breneman and Wiberg.
    /// @param spacing_ang Grid spacing [Å] (> 0).
    /// @param band_ang Width of the band beyond the vdW surface and padding of the
    ///        bounding box [Å] (≥ 0).
    /// @throws std::invalid_argument when a value is out of range.
    explicit ChelpgCharges(double spacing_ang = 0.3, double band_ang = 2.8);

    /// @return Grid spacing [Å].
    [[nodiscard]] double spacing_ang() const { return spacing_ang_; }
    /// @return Width of the band beyond the vdW surface [Å].
    [[nodiscard]] double band_ang() const { return band_ang_; }

    /// @brief Generate the CHELPG sampling grid for a geometry.
    /// @param frame Geometry (positions in Frame length units, species Z in `kAtom_atomic_number`).
    /// @return Grid points in Frame length units, in the documented deterministic order.
    /// @throws std::invalid_argument for an element without a Bondi radius.
    /// @throws std::invalid_argument for an empty geometry.
    [[nodiscard]] std::vector<std::array<double, 3>> grid(const cpu::Frame& frame) const;

    /// @brief Run restricted HF and fit its resident density before release.
    ///
    /// The orbital gradient norm must also converge to 1e-11 or below.
    /// After success, method.energy() [Hartree] and method.iterations() describe
    /// this fit. The fit clears prior Löwdin populations and the RHF reference.
    /// method.result_handle() throws even if you enabled set_lowdin().
    /// Run method.calc_energy(frame) separately to retain a reference, or call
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
    [[nodiscard]] std::vector<double> fit_potential(const std::vector<double>& V,
                                                    const std::vector<std::array<double, 3>>& points,
                                                    const cpu::Frame& frame, double total,
                                                    std::optional<units::Unit> potential_unit = {},
                                                    std::optional<units::Unit> grid_unit = {}) const;

  private:
    double spacing_ang_;
    double band_ang_;
};
} // namespace ATV::cuda
