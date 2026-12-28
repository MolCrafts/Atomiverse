/// @file cuda/potentials/improper_harmonic.cuh
/// @brief Signed harmonic improper torsion on CUDA.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda
{

/// @brief Evaluate K (χ − χ₀)² on Frame improper tuples, with signed χ in
///        [−π, π] and no wrapping of the displacement.
class ImproperHarmonic final : public Potential
{
  public:
    /// @brief Construct from coefficients indexed by improper type.
    /// @param K Force constants [run energy units/rad²].
    /// @param chi0 Equilibrium angles [rad].
    /// @throws std::invalid_argument for empty, mismatched or non-finite inputs.
    ImproperHarmonic(std::vector<double> K, std::vector<double> chi0);
    ~ImproperHarmonic() override;
    ImproperHarmonic(const ImproperHarmonic&) = delete;
    ImproperHarmonic& operator=(const ImproperHarmonic&) = delete;
    ImproperHarmonic(ImproperHarmonic&&) noexcept;
    ImproperHarmonic& operator=(ImproperHarmonic&&) noexcept;

    /// @brief Identify the potential.
    /// @return The style name.
    [[nodiscard]] std::string name() const override { return "harmonic_improper"; }
    /// @brief Classify the potential for profiling.
    /// @return The bonded category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Select the rRESPA level.
    /// @return The improper term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::improper; }
    /// @brief Report CUDA graph support.
    /// @return True for the allocation-free launch.
    [[nodiscard]] bool graph_capturable() const override { return true; }

    /// @brief Validate topology types and upload coefficients.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate forces, improper energy and virial.
    /// @param ctx Launch context.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release device coefficients.
    /// @param ctx Destruction context.
    void destroy(const DestroyContext& ctx) override;

  private:
    std::vector<double> K_, chi0_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
