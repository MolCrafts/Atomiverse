/// @file cpu/potentials/internal/point_dipole_pair.h
/// @brief Shared half-list and torque accounting for fixed point dipoles.
#pragma once

#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_partition.h"
#include "atomiverse/cpu/potentials/special_scale.h"

namespace ATV::cpu::internal
{
class PointDipolePair : public PairPotential
{
  public:
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @return Default LJ cutoff in run length units.
    [[nodiscard]] double cut_lj() const { return table_.cutoff(); }
    /// @return Electrostatic cutoff in run length units.
    [[nodiscard]] double cut_coul() const { return cut_coul_; }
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

  protected:
    PointDipolePair(std::vector<LJTypeCoeff> coeffs, double cut_lj, std::optional<double> cut_coul);
    void require_configurable_() const;
    struct Tangent
    {
        double edge_force, coul_sq, inv_coul, scale;
    };
    [[nodiscard]] double default_reach() const { return std::max(table_.max_cutoff(), cut_coul_); }

  private:
    std::vector<Tangent> tangents_;

    LJTypeTable table_;
    double cut_coul_;

    virtual void resolve_coefficients(int count, LJTypeTable& table, std::vector<Tangent>& tangents) const = 0;
    void compute(const LaunchContext& ctx) final;
    md::SpecialScaleTable lj_, electro_;
    md::PairRowPartition partition_;
    const PairList* source_ = nullptr;
    unsigned long long version_ = 0;
    md::ChunkForces torques_;
    std::vector<std::array<double, 4>> parts_;
};
} // namespace ATV::cpu::internal
