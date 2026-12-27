/// Port of LAMMPS src/MOLECULE/angle_cosine_squared.cpp and src/angle.cpp
/// (c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
#pragma once
#include "atomiverse/cuda/potentials/angle.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda {
/// @brief K(cos θ − cos θ₀)² on independently imaged Frame angle legs.
/// Collinear legs are valid, zero-length legs cause a force fault.
class AngleCosineSquared : public Angle {
  public:
    /// @brief Specify equally sized finite tables indexed from zero.
    /// @param K Bend stiffness [energy].
    /// @param theta0 Equilibrium angle [rad].
    /// @throws std::invalid_argument for invalid or empty tables.
    AngleCosineSquared(std::vector<double> K, std::vector<double> theta0);

    ~AngleCosineSquared() override;
    AngleCosineSquared(AngleCosineSquared&&) noexcept;
    AngleCosineSquared& operator=(AngleCosineSquared&&) noexcept;
    /// @brief Identify this style.
    /// @return The squared cosine angle style name.
    std::string name() const override { return "cosine_squared_angle"; }
    /// @brief Report CUDA graph support.
    /// @return Always true.
    bool graph_capturable() const override { return true; }
    /// @brief Validate angle types and upload coefficients.
    /// @param ctx Setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Release the coefficient table.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda
