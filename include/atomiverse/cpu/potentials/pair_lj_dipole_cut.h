/// @file cpu/potentials/pair_lj_dipole_cut.h
/// @brief Cutoff LJ sites with permanent point dipoles.
#pragma once

#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_partition.h"
#include "atomiverse/cpu/potentials/special_scale.h"

namespace ATV::cpu
{
/// @brief Evaluate LJ, charge and permanent point moments in one half-list pass.
/// The moments stay fixed in laboratory coordinates. Torque is minus the
/// derivative with respect to an active rotation about the site.
class PairLJDipoleCut final : public PairPotential
{
  public:
    /// @brief Construct with Lorentz–Berthelot mixing and unshifted interactions.
    /// @param coeffs Symmetric LJ rows in run energy and length units.
    /// @param cut_lj Default LJ cutoff in run length units.
    /// @param cut_coul Electrostatic cutoff in run length units, default cut_lj.
    PairLJDipoleCut(std::vector<LJTypeCoeff> coeffs, double cut_lj, std::optional<double> cut_coul = std::nullopt);
    [[nodiscard]] std::string name() const override { return "lj/cut/dipole/cut"; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @return Default LJ cutoff in run length units.
    [[nodiscard]] double cut_lj() const { return table_.cutoff(); }
    /// @return Electrostatic cutoff in run length units.
    [[nodiscard]] double cut_coul() const { return cut_coul_; }
    /// @return Whether each LJ energy is shifted to zero at its cutoff.
    [[nodiscard]] bool energy_shift() const { return shift_; }
    /// @brief Configure the LJ energy shift before building.
    /// @param on Enable subtraction of each pair's cutoff energy.
    /// @throws std::logic_error while a driver holds the built evaluator.
    void set_energy_shift(bool on)
    {
        require_configurable_();
        shift_ = on;
    }
    /// @brief Read the configured special-bond weights.
    /// @return Dimensionless LJ then electrostatic weights, each in 1–2, 1–3, 1–4 order.
    [[nodiscard]] std::array<double, 6> special_bonds() const
    {
        const auto& lj = lj_.weights();
        const auto& c = electro_.weights();
        return {lj[0], lj[1], lj[2], c[0], c[1], c[2]};
    }
    /// @brief Set dimensionless weights for bonded neighbours before building.
    /// @param lj12 LJ weight for one bond.
    /// @param lj13 LJ weight for two bonds.
    /// @param lj14 LJ weight for three bonds.
    /// @param c12 Electrostatic weight for one bond.
    /// @param c13 Electrostatic weight for two bonds.
    /// @param c14 Electrostatic weight for three bonds.
    /// @throws std::logic_error while a driver holds the built evaluator.
    void set_special_bonds(double lj12, double lj13, double lj14, double c12, double c13, double c14);
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    void require_configurable_() const;
    void compute(const LaunchContext& ctx) override;
    LJTypeTable table_;
    double cut_coul_;
    bool shift_ = false;
    md::SpecialScaleTable lj_, electro_;
    md::PairRowPartition partition_;
    const PairList* source_ = nullptr;
    unsigned long long version_ = 0;
    md::ChunkForces torques_;
    std::vector<std::array<double, 4>> parts_;
};
} // namespace ATV::cpu
