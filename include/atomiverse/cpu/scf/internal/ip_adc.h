#pragma once

#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal {

/// Dense, signed PySCF IP operator in the exchange-closed packed space.
xt::xtensor<double, 2> ip_adc_matrix(ATV::scf::internal::IpAdcSpace space,
                                     const xt::xtensor<double, 2>& mij,
                                     const xt::xtensor<double, 4>& ovoo,
                                     const xt::xtensor<double, 1>& eps);

} // namespace ATV::cpu::scf::internal
