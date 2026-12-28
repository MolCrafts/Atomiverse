/// @file cuda/potentials/coul_long.cuh
/// @brief Real-space screened Coulomb — CUDA.
///
/// Short-range half of an Ewald/PME split: `erfc(αr)/r` on the cluster-tile
/// engine shared with `PairLJCut` and `PairLJCutCoulLong`. Must share α with
/// `cuda::KSpaceEwald` / `cuda::KSpacePME`.
#pragma once

#include <memory>
#include <string>

#include "atomiverse/core/precision.h"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/component/long_range_protocol.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/pair.cuh"

namespace ATV::cuda
{

/// @brief Real-space screened Coulomb force/energy (Ewald/PME real part).
class CoulLong : public Pair, public LongRangeParticipant, public CurvatureSource
{
  public:
    /// @param alpha  Ewald splitting parameter α [1/Å]. Must match reciprocal.
    /// @param cutoff Real-space cutoff [Å] (≤ the neighbor-list cutoff).
    CoulLong(double alpha, double cutoff);
    /// @brief Scale nearest bond shells before build. Defaults to unity.
    /// @param s12 Dimensionless weight at one bond.
    /// @param s13 Dimensionless weight at two bonds.
    /// @param s14 Dimensionless weight at three bonds.
    void set_special_bonds(double s12, double s13, double s14);
    ~CoulLong() override;
    CoulLong(const CoulLong&) = delete;
    CoulLong& operator=(const CoulLong&) = delete;
    CoulLong(CoulLong&&) noexcept;
    CoulLong& operator=(CoulLong&&) noexcept;

    [[nodiscard]] std::string name() const override { return "coul/long"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] const LongRangeParticipant* as_long_range_participant() const override { return this; }
    [[nodiscard]] LongRangeContract long_range_contract() const override
    {
        return {LongRangeRole::RealSpace, static_cast<AccReal>(alpha_), static_cast<AccReal>(pair_cutoff()),
                static_cast<AccReal>(0)};
    }

    CurvatureSource* as_curvature_source() override { return this; }
    void add_curvature(const LaunchContext& ctx, const CurvatureRows& rows) override;

    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    double alpha_;

    /// Cluster-tile engine (packed tiles, slot charges, partials), sized in
    /// build(); compute() only launches.
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
