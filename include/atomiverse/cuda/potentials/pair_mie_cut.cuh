/// @brief Normalized Mie pair potential with a hard radial cutoff.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/potentials/internal/mie_cut.h"
#include <memory>
namespace ATV::cuda
{
/// @brief C ε [(σ/r)^n − (σ/r)^m], normalized to minimum −ε before shifting.
class PairMieCut final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Uniform coefficients, independent of atom type.
    /// @param epsilon Well depth [energy].
    /// @param sigma Zero crossing [length].
    /// @param n Repulsive exponent, greater than m.
    /// @param m Positive attractive exponent.
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights.
    PairMieCut(double epsilon, double sigma, double n, double m, double cutoff, bool shift = false,
               std::array<double, 3> special = {1, 1, 1});

    /// @brief Symmetric type table with explicit overrides.
    /// @param coeffs (i,j) to ε [energy], σ [length], n, m and optional
    /// radius [length]. Supply diagonals for types 0 through the largest id.
    /// @param cutoff Default radius [length].
    /// @param mix geometric, arithmetic or sixthpower.
    /// @param shift Subtract each pair's cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights.
    PairMieCut(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
               const std::string& mix = "geometric", bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Install a resolved coefficient table for local tile evaluation.
    /// @param table Normalized coefficients in run units.
    explicit PairMieCut(const potentials::internal::MieCutTable& table);

    /// @brief Release the coefficient table and any remaining device storage.
    ~PairMieCut() override;
    PairMieCut(const PairMieCut&) = delete;
    PairMieCut& operator=(const PairMieCut&) = delete;

    /// @brief Take ownership of another potential's coefficients and tile state.
    /// @param other Source potential.
    PairMieCut(PairMieCut&& other) noexcept;

    /// @brief Replace this potential's coefficients and tile state by move.
    /// @param other Source potential.
    /// @return A reference to this potential.
    PairMieCut& operator=(PairMieCut&& other) noexcept;

    /// @brief Identify the pair style.
    /// @return The style name `mie/cut`.
    [[nodiscard]] std::string name() const override { return "mie/cut"; }

    /// @brief Report whether force evaluation supports CUDA graph capture.
    /// @return Always true.
    [[nodiscard]] bool graph_capturable() const override { return true; }

    /// @brief Schedule the interaction at the pair level of rRESPA.
    /// @return The pair term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }

    /// @brief Request a neighbor list from the driver.
    /// @return This evaluator's neighbor requirements.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }

    /// @brief Report the largest resolved pair radius.
    /// @return Maximum cutoff [length].
    [[nodiscard]] double pair_cutoff() const;

    /// @brief Report the required neighbor coverage.
    /// @return Maximum cutoff [length].
    [[nodiscard]] double neighbor_cutoff() const override { return pair_cutoff(); }

    /// @brief Evaluate Mie interactions on the neighbor tiles.
    /// @param ctx Driver launch context for this force evaluation.
    void launch(const LaunchContext& ctx) override;

    /// @brief Validate atom types, upload coefficients and prepare the tiles.
    /// @param ctx Driver setup context containing the device frame.
    void build(const BuildContext& ctx) override;

    /// @brief Release tile resources and device coefficients.
    /// @param ctx Driver teardown context (unused).
    void destroy(const DestroyContext& ctx) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda
