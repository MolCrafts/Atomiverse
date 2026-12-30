#pragma once

#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include "atomiverse/cpu/scf/adc.h"
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{
class SlaterDeterminant;

namespace internal
{
class ExactJK;
struct IntegralView;

enum class IpOrder
{
    Strict,
    Extended
};

/// IP spectrum on a validated determinant. Only ordinary strict IP supports densities.
IPADC2Result ip_adc_spectrum(const IntegralView& pack, const ExactJK* cache, const SlaterDeterminant& det,
                             ATV::scf::internal::IpAdcSpace space, int n_states, IpOrder order,
                             IPADC2DensityResult* density);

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

} // namespace internal
} // namespace ATV::cpu::scf
