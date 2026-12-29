#pragma once
#include "atomiverse/cpu/component/potential.h"
#include <array>
#include <complex>
#include <vector>

namespace ATV::cpu
{
/// @brief Reaction field of an isolated fixed sphere with a linearized
/// Poisson–Boltzmann exterior. Includes self interactions. Every charge must
/// lie strictly inside. No direct Coulomb, periodic images or surface term.
/// The virial uses position relative to the center at fixed cavity radius.
class PbSphere final : public Potential
{
  public:
    /// @brief Construct the truncated spherical expansion.
    /// @param center Fixed Cartesian center in run lengths.
    /// @param radius Positive cavity radius in run lengths.
    /// @param solute_dielectric Positive interior relative permittivity.
    /// @param solvent_dielectric Positive exterior relative permittivity.
    /// @param kappa Exterior inverse Debye length in inverse run lengths.
    /// @param order Highest retained degree (nonnegative).
    PbSphere(std::array<double, 3> center, double radius, double solute_dielectric, double solvent_dielectric,
             double kappa, int order);
    /// @brief Identify the potential.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "pb/sphere"; }
    /// @brief All charges contribute to the same moments.
    /// @return Always true.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Prepare coefficients and thread storage.
    /// @param ctx Driver setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Add reaction energy and requested forces and virial.
    /// @param ctx Current evaluation context.
    void launch(const LaunchContext& ctx) override;

  private:
    struct Mode
    {
        double linear, radial, weight;
    };
    std::array<double, 3> center_;
    double radius_, inside_, outside_, kappa_, scale_ = 0;
    int order_;
    std::vector<Mode> modes_;
    std::vector<std::complex<double>> moments_;
};
} // namespace ATV::cpu
