/// @brief Typed Fourier bending on the CUDA angle list.
#pragma once

#include "atomiverse/core/internal/angle_fourier.h"
#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/potentials/angle.cuh"

namespace ATV {
namespace cuda {

/// @brief Per-type K(C0 + C1 cos θ + C2 cos 2θ) on two nonzero legs.
class AngleFourier : public Angle {
  public:
    /// @brief Set equally sized finite tables indexed by zero-based angle type.
    /// @param K Energy scale in run units.
    /// @param C0 Constant term (dimensionless).
    /// @param C1 First harmonic (dimensionless).
    /// @param C2 Second harmonic (dimensionless).
    explicit AngleFourier(const std::vector<double>& K,
                          const std::vector<double>& C0,
                          const std::vector<double>& C1,
                          const std::vector<double>& C2);
    /// @brief Copy coefficients from a local Fourier evaluator.
    /// @param rows Per-type scales in run energy units and dimensionless harmonics.
    explicit AngleFourier(const std::vector<ATV::internal::FourierRow>& rows);
    ~AngleFourier() override;
    AngleFourier(AngleFourier&&) noexcept;
    AngleFourier& operator=(AngleFourier&&) noexcept;

    std::string name() const override { return "fourier_angle"; }
    bool graph_capturable() const override { return true; }

    /// @brief Upload coefficients and check every angle type against it (one D2H of the
    ///        angle types, at build only).
    /// @throws std::invalid_argument on an angle type outside the coefficient table.
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace cuda
} // namespace ATV
