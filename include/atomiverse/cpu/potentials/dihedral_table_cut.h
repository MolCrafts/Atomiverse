#pragma once
#include "atomiverse/cpu/potentials/dihedral_table.h"

namespace ATV::cpu
{
/// @brief Periodic torsion weighted by the two adjacent bond angles.
/// Each bend contributes K(1 - (max(0, θ - θ_lo)/(θ_hi - θ_lo))²),
/// including the negative continuation beyond θ_hi (Salerno and Bernstein,
/// doi:10.1021/acs.jctc.7b01229). The torsional force is scaled by
/// min(1, |sin φ| / 1e-7) near planar tuples. The bend forces are unaffected.
class DihedralTableCut final : public DihedralTable
{
  public:
    /// @brief Resample the periodic tables and set one taper per zero-based type.
    /// @param angles Increasing knots [rad] spanning less than one turn, at least three for splines.
    /// @param energies Energy samples [run energy units], including the offset used for bending forces.
    /// @param torques Negative derivatives [energy/rad] or empty rows as in DihedralTable.
    /// @param points Uniform grid points per turn (at least three).
    /// @param K Dimensionless bend amplitudes, applied twice per tuple.
    /// @param theta_lo Onset angles [rad], nonnegative.
    /// @param theta_hi First zeros [rad], above onset and at most π.
    /// @param spline Use periodic cubic interpolation instead of linear.
    DihedralTableCut(Samples angles, const Samples& energies, const Samples& torques, int points, std::vector<double> K,
                     std::vector<double> theta_lo, std::vector<double> theta_hi, bool spline = false);

    /// @brief Identify the weighted style in profiles.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "table_cut_dihedral"; }
    /// @brief Read the per-bend amplitudes.
    /// @return Dimensionless values by type.
    [[nodiscard]] const std::vector<double>& K() const { return k_; }
    /// @brief Read the taper onsets.
    /// @return Angles [rad] by type.
    [[nodiscard]] const std::vector<double>& theta_lo() const { return lo_; }
    /// @brief Read the taper zeros.
    /// @return Angles [rad] by type.
    [[nodiscard]] const std::vector<double>& theta_hi() const { return hi_; }
    /// @brief Accumulate the weighted energy and requested forces and virial.
    /// @param ctx Driver evaluation context.
    /// @throws std::runtime_error if assignment through DihedralTable changed the number of tables.
    void launch(const LaunchContext& ctx) override;

  private:
    struct Taper
    {
        double amplitude, onset, cosine, inverse_width;
    };
    std::vector<double> k_, lo_, hi_;
    std::vector<Taper> taper_;
};
} // namespace ATV::cpu
