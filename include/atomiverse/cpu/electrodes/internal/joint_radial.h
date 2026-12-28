#pragma once
namespace ATV::cpu::electrodes::internal {
/// Radial derivatives D=(1/r)d/dr. Thole changes only multipole terms.
struct JointRadial {
    double value, charge_gradient, gradient, hessian, third;
    /// Regular self when r=0. gamma=0 denotes points, damping multiplies r³.
    JointRadial(double r, double beta, double gamma, double damping);
};
} // namespace ATV::cpu::electrodes::internal
