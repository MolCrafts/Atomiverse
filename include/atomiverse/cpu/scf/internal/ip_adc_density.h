#pragma once

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
/// Unrelaxed spatial densities from metric-normalized rows (u_i,Z_ajk).
xt::xtensor<double, 3> ip_adc_density(const xt::xtensor<double, 4>& g, const xt::xtensor<double, 4>& t,
                                      const xt::xtensor<double, 1>& eps, const xt::xtensor<double, 2>& right);
} // namespace ATV::cpu::scf::internal
