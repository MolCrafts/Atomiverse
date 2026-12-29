#pragma once
#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

namespace ATV::cpu::scf::internal
{
class EomEa
{
  public:
    using Vector = std::vector<double>;
    EomEa(const xt::xtensor<double, 4>& eri, const xt::xtensor<double, 2>& singles,
          const xt::xtensor<double, 4>& doubles, const xt::xtensor<double, 1>& eps);
    [[nodiscard]] Vector apply(const Vector& x) const;
    [[nodiscard]] EOMEACCSDResult solve(int roots) const;
    [[nodiscard]] const Vector& diagonal() const { return diag; }

  private:
    int o, v;
    // Exchange particles and holes in the full ordered-pair layout.
    ATV::scf::internal::IpAdcSpace space;
    const xt::xtensor<double, 4>& t;
    Vector diag;
    xt::xtensor<double, 2> loo, lvv, direct, exchange;
    xt::xtensor<double, 4> w, up, down, g;
};
} // namespace ATV::cpu::scf::internal
