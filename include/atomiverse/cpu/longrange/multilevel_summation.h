#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include <array>
#include <memory>

namespace ATV::cpu
{
/// @brief Open-boundary Coulomb energy, forces and extensive virial for a neutral set of point ions.
/// Includes both the short-range correction and the multilevel grid sum.
/// Requires a fixed positive diagonal cell and an unscaled half neighbor list.
class MultilevelSummation final : public PairPotential
{
  public:
    /// @brief Select a Taylor split and its matching cardinal interpolation.
    /// @param cutoff Short-range radius [run length units].
    /// @param mesh Finest interval counts along x, y and z, each a power of two.
    /// @param order Even interpolation order from 4 to 10.
    MultilevelSummation(double cutoff, std::array<int, 3> mesh, int order = 10);
    MultilevelSummation(MultilevelSummation&&) noexcept;
    MultilevelSummation& operator=(MultilevelSummation&&) = delete;
    MultilevelSummation(const MultilevelSummation&) = delete;
    MultilevelSummation& operator=(const MultilevelSummation&) = delete;
    ~MultilevelSummation() override;

    /// @brief Return the finest mesh interval counts.
    [[nodiscard]] std::array<int, 3> mesh() const { return mesh_; }
    /// @brief Return the interpolation order.
    [[nodiscard]] int order() const { return order_; }
    [[nodiscard]] std::string name() const override { return "MultilevelSummation"; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields{GhostField::read_stable(kAtom_charge, "MultilevelSummation")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct State;
    std::array<int, 3> mesh_;
    int order_;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cpu
