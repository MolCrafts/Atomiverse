#pragma once

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// Second-order singles and spin-adapted doubles shared by charged ADC(2).
struct AdcAmplitudes
{
    /// g(p,q,a,i) = (pq|ai), t(i,j,a,b) = first-order doubles.
    AdcAmplitudes(const xt::xtensor<double, 4>& g, const xt::xtensor<double, 4>& t, const xt::xtensor<double, 1>& eps);
    xt::xtensor<double, 4> spin;
    xt::xtensor<double, 2> singles;
};
} // namespace ATV::cpu::scf::internal
