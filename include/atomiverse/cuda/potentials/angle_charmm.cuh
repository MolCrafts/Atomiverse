/// Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
/// (e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
#pragma once
#include "atomiverse/cuda/potentials/angle.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda {
/// @brief Per-type K(θ−θ₀)² + Kub(rᵢₖ−r₀)² on Frame angles.
/// Both springs include the conventional half factor in their coefficients.
/// The two minimum-image legs define the endpoint separation.
class AngleCharmm : public Angle {
  public:
    /// @brief Specify equally sized finite tables indexed from zero.
    /// @param K Bend stiffness [energy/rad²].
    /// @param theta0 Equilibrium angle [rad].
    /// @param Kub Endpoint stiffness [energy/length²].
    /// @param r0 Equilibrium endpoint distance [length].
    /// @throws std::invalid_argument for invalid or empty tables.
    AngleCharmm(std::vector<double> K, std::vector<double> theta0,
                std::vector<double> Kub, std::vector<double> r0);

    ~AngleCharmm() override;
    AngleCharmm(AngleCharmm&&) noexcept;
    AngleCharmm& operator=(AngleCharmm&&) noexcept;
    /// @brief Identify this style.
    /// @return The CHARMM angle style name.
    std::string name() const override { return "charmm_angle"; }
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
