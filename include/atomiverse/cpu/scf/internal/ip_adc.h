#pragma once

#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{

/// Dense, signed IP operator in the exchange-closed packed space.
xt::xtensor<double, 2> ip_adc_matrix(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij,
                                     const xt::xtensor<double, 4>& ovoo, const xt::xtensor<double, 1>& eps);

/// Physical right vectors, one row per root, normalized in diag(I, 2I-P).
struct IpAdcVectors
{
    xt::xtensor<double, 2> right;
    std::vector<double> residual_norm_ha;
};

/// Lowest eligible roots, including satellites when the request spans poles.
std::vector<double> ip_adc_roots(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij,
                                 const xt::xtensor<double, 4>& ovoo, const xt::xtensor<double, 1>& eps, int count,
                                 IpAdcVectors* vectors = nullptr);

} // namespace ATV::cpu::scf::internal
