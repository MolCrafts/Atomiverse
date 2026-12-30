#pragma once
#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"

namespace ATV::cpu::scf::internal
{
/// Right 1p + 2p1h operator on a checked UCCSD iterate. Each entry represents
/// one normalized determinant, with the added spin first in a mixed pair.
class UeomEa
{
  public:
    struct Entry
    {
        int j, a, b; // j < 0 for a single particle a
    };
    using Sector = std::vector<Entry>;
    using Vector = std::vector<double>;
    static Sector sector(const CCSDSolution& s, bool beta);
    static void check_count(const CCSDSolution& s, int roots);

    explicit UeomEa(const UccsdCycle& cycle);
    [[nodiscard]] Vector diagonal(const Sector& space) const;
    [[nodiscard]] Vector apply(const Sector& space, const Vector& x) const;
    [[nodiscard]] EOMEACCSDResult solve(int roots) const;

  private:
    const CCSDSolution& s_;
    const xt::xtensor<double, 2>& fov_;
    xt::xtensor<double, 2> foo_, fvv_;
    xt::xtensor<double, 4> wvvvv_, ring_, coupling_;
};
} // namespace ATV::cpu::scf::internal
