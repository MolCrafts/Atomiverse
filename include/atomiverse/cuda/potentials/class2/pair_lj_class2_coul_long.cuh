/// @file cuda/potentials/class2/pair_lj_class2_coul_long.cuh
/// @brief PCFF 9-6 LJ and real-space Ewald on the cluster-tile engine.
#pragma once

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cuda/component/long_range_protocol.cuh"
#include "atomiverse/cuda/potentials/pair.cuh"
#include "atomiverse/potentials/class2/lj_class2_table.h"

#include <array>
#include <memory>
#include <vector>

namespace ATV::cuda
{

/// @brief Single-GPU class2 9-6 pair with Ewald real-space Coulomb, the CUDA
///        twin of `cpu::PairLJClass2CoulLong` (same constructor arguments).
///
/// Every pair reads its record from a device copy of
/// `LJClass2TypeTable` (sixthpower mixing, explicit IJ rows win). A pair
/// whose nearest bond-graph shell has weights ≠ (1, 1) is masked out of the
/// tiles and evaluated by the shared exception pass. The tail adds
/// etail/V and ptail/V with V read on the device from the live cell.
/// Reciprocal space is a separate component at the same α.
class PairLJClass2CoulLong final : public Pair, public LongRangeParticipant
{
  public:
    /// @brief Construct a class2 9-6 pair with Ewald real-space Coulomb.
    /// @param rows Diagonal and optional explicit IJ rows (ε [energy], σ at
    ///        the minimum [length], optional LJ cutoff [length]).
    /// @param alpha Ewald splitting parameter [inverse length].
    /// @param cutoff Coulomb and default LJ cutoff [length].
    /// @param lj_weights LJ weights for 1-2, 1-3 and 1-4 neighbors.
    /// @param coul_weights Coulomb weights for those neighbors.
    /// @param tail Include the homogeneous LJ energy and virial tails.
    /// @throws std::invalid_argument on a bad row, a non-positive α or
    ///         cutoff, or a weight outside [0, 1].
    PairLJClass2CoulLong(std::vector<LJTypeCoeff> rows, double alpha, double cutoff, std::array<double, 3> lj_weights,
                         std::array<double, 3> coul_weights, bool tail);
    ~PairLJClass2CoulLong() override;
    PairLJClass2CoulLong(const PairLJClass2CoulLong&) = delete;
    PairLJClass2CoulLong& operator=(const PairLJClass2CoulLong&) = delete;
    PairLJClass2CoulLong(PairLJClass2CoulLong&&) noexcept;
    PairLJClass2CoulLong& operator=(PairLJClass2CoulLong&&) noexcept;

    [[nodiscard]] std::string name() const override { return "lj/class2/coul/long"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] const LongRangeParticipant* as_long_range_participant() const override { return this; }
    [[nodiscard]] LongRangeContract long_range_contract() const override
    {
        return {LongRangeRole::RealSpace, static_cast<AccReal>(alpha_), static_cast<AccReal>(cut_coul_), 0};
    }
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    LJClass2TypeTable table_;
    double alpha_;
    double cut_coul_;
    double lj_[4] = {1.0, 1.0, 1.0, 1.0};   ///< Index = graph distance.
    double coul_[4] = {1.0, 1.0, 1.0, 1.0}; ///< Index = graph distance.
    bool tail_;
    LJTail tail_pref_{}; ///< Prefactors from the build-time type counts.
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
