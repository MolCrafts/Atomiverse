/// @brief Typed Fourier bending on the CUDA angle list.
#pragma once

#include "atomiverse/core/internal/angle_fourier.h"
#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda
{

/// @brief Per-type K(C0 + C1 cos θ + C2 cos 2θ) on two nonzero legs.
class AngleFourier : public Potential
{
  public:
    /// @brief Set equally sized finite tables indexed by zero-based angle type.
    /// @param K Energy scale in run units.
    /// @param C0 Constant term (dimensionless).
    /// @param C1 First harmonic (dimensionless).
    /// @param C2 Second harmonic (dimensionless).
    explicit AngleFourier(const std::vector<double>& K, const std::vector<double>& C0, const std::vector<double>& C1,
                          const std::vector<double>& C2);
    /// @brief Copy coefficients from a local Fourier evaluator.
    /// @param rows Per-type scales in run energy units and dimensionless harmonics.
    explicit AngleFourier(const std::vector<ATV::internal::FourierRow>& rows);
    /// @brief Release host coefficient storage after teardown.
    ~AngleFourier() override;
    AngleFourier(const AngleFourier&) = delete;
    AngleFourier& operator=(const AngleFourier&) = delete;
    /// @brief Transfer coefficient storage.
    /// @param other Source evaluator.
    AngleFourier(AngleFourier&& other) noexcept;
    /// @brief Replace coefficient storage by moving from another evaluator.
    /// @param other Source evaluator.
    /// @return This evaluator.
    AngleFourier& operator=(AngleFourier&& other) noexcept;

    /// @brief Identify this potential in diagnostics.
    /// @return The style name.
    [[nodiscard]] std::string name() const override { return "fourier_angle"; }
    /// @brief Report CUDA graph support.
    /// @return True because launch uses preallocated storage.
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Group angle work with bonded interactions.
    /// @return The bonded profiling category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Select the rRESPA level for bending forces.
    /// @return The angle term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::angle; }

    /// @brief Validate angle types and upload coefficients.
    /// @param ctx Setup context containing the device angle list.
    /// @throws std::invalid_argument on an angle type outside the coefficient table.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate bending forces and requested energy and stress.
    /// @param ctx Device frame, stream and requested observables.
    void launch(const LaunchContext& ctx) final;
    /// @brief Free device coefficients.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
