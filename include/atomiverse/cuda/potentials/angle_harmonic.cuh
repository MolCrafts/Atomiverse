/// @file cuda/potentials/angle_harmonic.cuh
/// @brief AngleHarmonic — V = K(θ − θ₀)² (CUDA).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cuda/potentials/angle.cuh"

namespace ATV::cuda
{

class AngleHarmonic : public Angle
{
  public:
    /// @param K      Spring constants per angle type [eV/rad²].
    /// @param theta0 Equilibrium angles per type [rad].
    AngleHarmonic(std::vector<double> K, std::vector<double> theta0);
    ~AngleHarmonic() override;
    AngleHarmonic(const AngleHarmonic&) = delete;
    AngleHarmonic& operator=(const AngleHarmonic&) = delete;
    AngleHarmonic(AngleHarmonic&&) noexcept;
    AngleHarmonic& operator=(AngleHarmonic&&) noexcept;

    [[nodiscard]] std::string name() const override { return "harmonic_angle"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] ForceAccess force_access() const override
    {
        return typeid(*this) == typeid(AngleHarmonic) ? ForceAccess::force : ForceAccess::barrier;
    }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    std::vector<double> K_, theta0_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
