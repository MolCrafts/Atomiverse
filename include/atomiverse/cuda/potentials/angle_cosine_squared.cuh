#pragma once
#include "atomiverse/cuda/component/potential.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda
{
/// @brief K(cos θ − cos θ₀)² on independently imaged Frame angle legs.
/// Collinear legs are valid, zero-length legs cause a force fault.
class AngleCosineSquared : public Potential
{
  public:
    /// @brief Specify equally sized finite tables indexed from zero.
    /// @param K Bend stiffness [energy].
    /// @param theta0 Equilibrium angle [rad].
    /// @throws std::invalid_argument for invalid or empty tables.
    AngleCosineSquared(std::vector<double> K, const std::vector<double>& theta0);

    ~AngleCosineSquared() override;
    AngleCosineSquared(const AngleCosineSquared&) = delete;
    AngleCosineSquared& operator=(const AngleCosineSquared&) = delete;
    AngleCosineSquared(AngleCosineSquared&&) noexcept;
    AngleCosineSquared& operator=(AngleCosineSquared&&) noexcept;
    /// @brief Identify this style.
    /// @return The squared cosine angle style name.
    [[nodiscard]] std::string name() const override { return "cosine_squared_angle"; }
    /// @brief Group bonded work in the profiler.
    /// @return The bond category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Select the angle force level for rRESPA.
    /// @return The angle term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::angle; }
    /// @brief Report CUDA graph support.
    /// @return Always true.
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Validate angle types and upload coefficients.
    /// @param ctx Setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Evaluate the angles on the current stream.
    /// @param ctx Force launch context.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the coefficient table.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda
