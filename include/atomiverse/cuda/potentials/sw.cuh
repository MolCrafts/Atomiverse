#pragma once
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/potentials/internal/sw_tables.h"
#include <memory>
#include <string_view>

namespace ATV::cpu
{
class SWPotential;
}

namespace ATV::cuda
{
/// @brief Single-device Stillinger–Weber potential in metal units.
/// Requires a full cluster list. Includes distinct periodic images of a row.
class StillingerWeber final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Evaluate silicon with the same lookup as the CPU evaluator.
    /// @param potential Silicon parameterization.
    /// @param threebody Include angular interactions.
    explicit StillingerWeber(const cpu::SWPotential& potential, bool threebody = true);
    /// @brief Evaluate the binary potential using Frame atomic numbers 31 and 7.
    /// @param name Parameterization name ("GaN").
    /// @param threebody Include angular interactions.
    explicit StillingerWeber(std::string_view name, bool threebody = true);
    ~StillingerWeber() override;
    StillingerWeber(const StillingerWeber&) = delete;
    StillingerWeber& operator=(const StillingerWeber&) = delete;
    StillingerWeber& operator=(StillingerWeber&&) = delete;
    StillingerWeber(StillingerWeber&&) noexcept;
    [[nodiscard]] std::string name() const override { return "sw"; }
    /// @brief Maximum physical leg length.
    /// @return Cutoff in angstrom.
    [[nodiscard]] double neighbor_cutoff() const override { return table_->cutoff; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
    const potentials::internal::SWTable* table_;
    bool threebody_;
};
} // namespace ATV::cuda
