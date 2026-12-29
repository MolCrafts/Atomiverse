#pragma once
#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include "atomiverse/cpu/scf/eom_ip_ccsd.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

namespace ATV::cpu::scf::internal
{
class CvsEomIp
{
  public:
    using Vector = std::vector<double>;
    CvsEomIp(const xt::xtensor<double, 4>& eri, const xt::xtensor<double, 2>& singles,
             const xt::xtensor<double, 4>& doubles, const xt::xtensor<double, 1>& eps, int core);
    [[nodiscard]] Vector apply(const Vector& x) const;
    [[nodiscard]] EOMIPCCSDResult solve(int roots) const;

  private:
    ATV::scf::internal::IpAdcSpace space;
    const xt::xtensor<double, 4>& t;
    int o, v, c;
    xt::xtensor<double, 2> loo, lvv, f;
    xt::xtensor<double, 4> h, w, q;
    xt::xtensor<double, 2> g, direct, exchange;
    Vector diagonal;
};
} // namespace ATV::cpu::scf::internal
