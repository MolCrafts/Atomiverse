/// @brief PCFF 9-6 LJ and real-space Ewald evaluator.
#pragma once
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/potentials/internal/screened_lj_walk.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/potentials/class2/lj_class2_table.h"
namespace ATV::cpu
{
/// @brief Evaluate the 9–6 Lennard-Jones and screened Coulomb interaction.
class PairLJClass2CoulLong final : public Pair, public LongRangeParticipant
{
  public:
    /// @brief Construct a class2 9-6 Lennard-Jones pair with Ewald real-space
    ///        Coulomb.
    /// @param rows Diagonal and optional explicit IJ rows (epsilon in energy,
    /// sigma at the minimum and optional LJ cutoff in length).
    /// @param alpha Ewald splitting parameter [inverse length].
    /// @param cutoff Coulomb and default LJ cutoff [length].
    /// @param lj_weights LJ weights for 1-2, 1-3 and 1-4 neighbors.
    /// @param coul_weights Coulomb weights for those neighbors.
    /// @param tail Include the homogeneous LJ energy and virial tails.
    PairLJClass2CoulLong(std::vector<LJTypeCoeff> rows, double alpha, double cutoff, std::array<double, 3> lj_weights,
                         std::array<double, 3> coul_weights, bool tail);
    [[nodiscard]] std::string name() const override { return "lj/class2/coul/long"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields{GhostField::read_stable(kAtom_type, "PairLJClass2CoulLong"),
                                           GhostField::read_stable(kAtom_charge, "PairLJClass2CoulLong")};
        return fields;
    }
    [[nodiscard]] const LongRangeParticipant* as_long_range_participant() const override { return this; }
    [[nodiscard]] LongRangeContract long_range_contract() const override
    {
        return {LongRangeRole::RealSpace, alpha_, static_cast<AccReal>(coul_cutoff_), 0};
    }
    /// @brief Constructor rows, as given [energy, length].
    /// @return Validated coefficient rows in run units.
    [[nodiscard]] const std::vector<LJTypeCoeff>& rows() const { return rows_; }
    /// @brief Ewald splitting parameter [inverse length].
    /// @return Ewald splitting parameter [inverse length].
    [[nodiscard]] double alpha() const { return alpha_; }
    /// @brief Coulomb and default LJ cutoff [length].
    /// @return Real-space Coulomb cutoff [length].
    [[nodiscard]] double coulomb_cutoff() const { return coul_cutoff_; }
    /// @brief LJ weights of 1-2, 1-3 and 1-4 neighbors.
    /// @return Lennard-Jones weights at bond distances one through three [dimensionless].
    [[nodiscard]] const std::array<double, 3>& lj_weights() const { return lj_weights_; }
    /// @brief Coulomb weights of 1-2, 1-3 and 1-4 neighbors.
    /// @return Coulomb weights at bond distances one through three [dimensionless].
    [[nodiscard]] const std::array<double, 3>& coul_weights() const { return coul_weights_; }
    /// @brief Whether the LJ tail energy and virial are included.
    /// @return True when the homogeneous tail correction is enabled.
    [[nodiscard]] bool tail() const { return tail_; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { walk_.destroy(); }
    [[nodiscard]] std::size_t memory_bytes() const override { return walk_.memory_bytes(); }

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<LJTypeCoeff> rows_;
    LJClass2TypeTable table_;
    double alpha_, coul_cutoff_;
    std::array<double, 3> lj_weights_, coul_weights_;
    bool tail_;
    internal::ScreenedLJWalk walk_;
};
} // namespace ATV::cpu
