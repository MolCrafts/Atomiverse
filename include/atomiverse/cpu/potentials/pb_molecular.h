/// @file cpu/potentials/pb_molecular.h
/// @brief Linearized molecular Poisson–Boltzmann reaction energy.
#pragma once

#include <array>
#include <vector>

namespace ATV::cpu
{
class Frame;

/// @brief Isolated molecular cavity on a fixed Cartesian grid. Energy only.
class PbMolecular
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

    /// @brief Write only the polar reaction energy to the Frame in run units.
    /// @param frame Complete molecule with positions, types, charges and declared units.
    void calc_energy(Frame& frame);

    /// @return Larger iteration count of the two solves in the last successful call.
    [[nodiscard]] int iterations() const { return iterations_; }
    /// @return Larger true relative L1 residual of the two solves, zero for zero sources.
    [[nodiscard]] double residual() const { return residual_; }

  private:
    std::vector<double> radii_;
    std::array<int, 3> shape_;
    std::array<double, 3> origin_;
    double h_, inside_, outside_, solvent_, ion_, kappa_;
    Boundary boundary_;
    double tolerance_;
    int limit_;
    int iterations_ = 0;
    double residual_ = 0;
};
} // namespace ATV::cpu
