#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>

namespace ATV::cuda
{
/// @brief Complete neutral xy-periodic point-charge interaction.
/// Use a single GPU, fixed orthorhombic cell and fixed charges.
/// The z image count tracks open motion. Rebuild before the occupied span
/// grows by more than 1/alpha. Install once without other Coulomb or k-space terms.
class Ewald2D final : public Pair
{
  public:
    /// @brief Select real and reciprocal truncations.
    /// @param alpha Screening coefficient [inverse run length].
    /// @param cutoff Real cutoff below half either planar period [run length].
    /// @param accuracy Dimensionless reciprocal Gaussian tail threshold.
    Ewald2D(double alpha, double cutoff, double accuracy = 1e-16);
    ~Ewald2D() override;
    Ewald2D(const Ewald2D&) = delete;
    Ewald2D& operator=(const Ewald2D&) = delete;
    Ewald2D& operator=(Ewald2D&&) = delete;
    Ewald2D(Ewald2D&&) noexcept;
    /// @brief Identify the interaction.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "ewald/2d"; }
    /// @brief Report CUDA graph support.
    /// @return True for the fixed slab.
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Check whether cached modes and tile charges remain valid.
    /// @param changes Frame edits since the last evaluation.
    /// @return False if identity, cell or charge changed.
    [[nodiscard]] bool supports_input_changes(InputChange changes) const override
    {
        return !has_input_change(changes, InputChange::Identity | InputChange::Cell | InputChange::Charge);
    }
    /// @brief Validate the slab and prepare device tables.
    /// @param ctx Driver setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Release tile and mode storage.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct State;
    std::unique_ptr<State> state_;
    double alpha_, accuracy_;
};
} // namespace ATV::cuda
