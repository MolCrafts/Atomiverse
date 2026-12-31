/// @file cpu/multiscale/internal/j2_increment.h
/// @brief Reversible trial at one small-strain material point.
#pragma once

#include "atomiverse/cpu/finite_element/internal/j2_return.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Symmetric tensor with ordinary shear in xx, yy, zz, xy, yz, xz order.
using J2Tensor = fem::internal::Tensor;

/// @brief Plastic strain and accumulated equivalent plastic strain, both dimensionless.
struct J2History
{
    J2Tensor plastic{};
    double alpha{};
};

/// @brief Energy densities at a point, or energies after integration over a cell.
struct J2Energy
{
    double elastic;             ///< Recoverable elastic energy at the endpoint.
    double hardening;           ///< Stored hardening energy at the endpoint.
    double yield_loss;          ///< Dissipation from plastic flow during the increment.
    double elastic_remainder;   ///< Elastic contribution to the backward Euler remainder.
    double hardening_remainder; ///< Hardening contribution to the backward Euler remainder.
    double work;                ///< Endpoint stress contracted with the total strain increment.
};

/// @brief Candidate history, stress [energy/volume] and energy densities [energy/volume].
struct J2Point
{
    J2History history;
    J2Tensor stress{};
    J2Energy energy{};
};

/// @brief Associative von Mises flow with linear isotropic hardening.
class J2Increment
{
  public:
    /// @param young Positive Young's modulus [energy/volume].
    /// @param poisson Poisson ratio in (-1, 0.5).
    /// @param yield Positive initial yield stress [energy/volume].
    /// @param hardening Positive hardening modulus [energy/volume].
    /// @throws std::invalid_argument For invalid parameters or unrepresentable moduli.
    J2Increment(double young, double poisson, double yield, double hardening);

    /// @brief Evaluate an increment without advancing the accepted state.
    /// @param before Total strain at the accepted endpoint.
    /// @param after Proposed total strain.
    /// @param accepted History at the accepted endpoint.
    /// @return The trial endpoint and its energy balance in consistent units.
    /// @throws std::exception For invalid inputs, inconsistent history or unresolved results.
    [[nodiscard]] J2Point trial(const J2Tensor& before, const J2Tensor& after, const J2History& accepted) const;

  private:
    double bulk_, shear_, lambda_, yield_, hardening_;
};

} // namespace ATV::cpu::multiscale::internal
