/// @file cpu/potentials/pb_molecular.h
/// @brief Linearized molecular Poisson–Boltzmann reaction energy.
#pragma once

#include "atomiverse/cpu/component/potential.h"
#include <array>
#include <memory>
#include <vector>

namespace ATV::cpu
{
/// @brief Isolated molecular cavity on a fixed Cartesian grid. Energy only.
class PbMolecular final : public Potential
{
  public:
    /// @brief Exterior Dirichlet data, zero or the screened field of the atomic charges.
    enum class Boundary
    {
        Grounded,
        Screened
    };

    /// @brief Specify the interior lattice and the two solvent exclusion surfaces.
    /// @param radii Intrinsic radii indexed by atom type, in run lengths.
    /// @param shape Interior node counts in x, y, z.
    /// @param origin Lower halo corner in run lengths (interior starts at index one).
    /// @param spacing Grid spacing in run lengths.
    /// @param solute_dielectric Relative permittivity inside the solvent surface.
    /// @param solvent_dielectric Relative permittivity outside.
    /// @param solvent_probe Radius added to each intrinsic radius, in run lengths.
    /// @param ion_probe Ion exclusion probe in run lengths, at least solvent_probe.
    /// @param kappa Inverse screening length in inverse run lengths.
    /// @param boundary Exterior potential rule for both solves.
    /// @param tolerance Maximum relative L1 residual per solve.
    /// @param max_iterations Iteration limit per solve.
    PbMolecular(std::vector<double> radii, std::array<int, 3> shape, std::array<double, 3> origin, double spacing,
                double solute_dielectric, double solvent_dielectric, double solvent_probe, double ion_probe,
                double kappa, Boundary boundary = Boundary::Grounded, double tolerance = 1e-12,
                int max_iterations = 500);

    /// @brief Copy settings and completed diagnostics with independent grid storage.
    /// @param other Source method.
    PbMolecular(const PbMolecular& other);
    /// @brief Replace settings and completed diagnostics, releasing any cached grid.
    /// @param other Source method.
    /// @return This method.
    PbMolecular& operator=(const PbMolecular& other);
    PbMolecular(PbMolecular&&) noexcept;
    PbMolecular& operator=(PbMolecular&&) noexcept;
    ~PbMolecular() override;

    /// @brief Identify the molecular reaction term.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "pb/molecular"; }
    /// @brief The field uses all charges on one grid.
    /// @return Always true.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief The moving dielectric interface has no implemented gradient.
    /// @return Always false.
    [[nodiscard]] bool provides_force() const override { return false; }
    /// @brief Allocate the fixed-grid workspace.
    /// @param ctx Driver setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Add polar energy without writing forces or stress.
    /// @param ctx Current evaluation context.
    void launch(const LaunchContext& ctx) override;

    /// @brief Write only the polar reaction energy to the Frame in run units.
    /// @param frame Complete molecule with positions, types, charges and declared units.
    void calc_energy(Frame& frame);

    /// @brief Intrinsic radii by type in run lengths.
    /// @return Radii setting.
    [[nodiscard]] const std::vector<double>& radii() const { return radii_; }
    /// @brief Interior node counts.
    /// @return Shape setting.
    [[nodiscard]] std::array<int, 3> shape() const { return shape_; }
    /// @brief Lower halo corner in run lengths.
    /// @return Origin setting.
    [[nodiscard]] std::array<double, 3> origin() const { return origin_; }
    /// @brief Mesh spacing in run lengths.
    /// @return Spacing setting.
    [[nodiscard]] double spacing() const { return h_; }
    /// @brief Relative permittivity of the solute.
    /// @return Solute dielectric setting.
    [[nodiscard]] double solute_dielectric() const { return inside_; }
    /// @brief Relative permittivity of the solvent.
    /// @return Solvent dielectric setting.
    [[nodiscard]] double solvent_dielectric() const { return outside_; }
    /// @brief Solvent probe radius in run lengths.
    /// @return Solvent probe setting.
    [[nodiscard]] double solvent_probe() const { return solvent_; }
    /// @brief Ion probe radius in run lengths.
    /// @return Ion probe setting.
    [[nodiscard]] double ion_probe() const { return ion_; }
    /// @brief Inverse screening length in inverse run lengths.
    /// @return Kappa setting.
    [[nodiscard]] double kappa() const { return kappa_; }
    /// @brief Exterior potential rule.
    /// @return Boundary setting.
    [[nodiscard]] Boundary boundary() const { return boundary_; }
    /// @brief Maximum relative L1 residual per solve.
    /// @return Tolerance setting.
    [[nodiscard]] double tolerance() const { return tolerance_; }
    /// @brief Iteration limit per solve.
    /// @return Max iterations setting.
    [[nodiscard]] int max_iterations() const { return limit_; }

    /// @brief Inspect the last completed calculation.
    /// @return Larger iteration count of the two solves in the last successful call.
    [[nodiscard]] int iterations() const;
    /// @brief Inspect the last completed calculation.
    /// @return Larger true relative L1 residual of the two solves, zero for zero sources.
    [[nodiscard]] double residual() const;

  private:
    std::vector<double> radii_;
    std::array<int, 3> shape_;
    std::array<double, 3> origin_;
    double h_, inside_, outside_, solvent_, ion_, kappa_;
    Boundary boundary_;
    double tolerance_;
    int limit_;
    struct State;
    std::unique_ptr<State> state_;
    double reaction(const Frame& frame, double coulomb);
};
} // namespace ATV::cpu
