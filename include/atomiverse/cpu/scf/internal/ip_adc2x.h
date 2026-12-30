#pragma once

#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include <vector>

namespace ATV::cpu::scf::internal
{
/// Symmetric CVS-IP-ADC(2)-x operator in (x, sqrt(2I-P) R) coordinates.
/// P exchanges the ordered holes. All blocks use chemists' integrals [Ha].
class IpAdc2x
{
  public:
    using Block = xt::xtensor<double, 4>;
    using Vector = std::vector<double>;
    IpAdc2x(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij, const linalg::RealVector& eps,
            const Block& ovoc, const Block& ovvo, const Block& oovv, const Block& coco, const Block& ccoo);

    [[nodiscard]] Vector apply(const Vector& x) const;
    [[nodiscard]] Vector roots(int count) const;

  private:
    ATV::scf::internal::IpAdcSpace space_;
    int virtuals_;
    Vector diagonal_;
    linalg::RealMatrix singles_, coupling_, holes_, attraction_, exchange_;
};
} // namespace ATV::cpu::scf::internal
