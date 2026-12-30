#pragma once
#include "atomiverse/cpu/scf/basis_data/ts_neutral.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"

namespace ATV::cpu::scf::internal
{
// Two sweeps. The reverse sweep contracts the volume adjoints in situ.
class TsGrid
{
  public:
    TsGrid(IntegralView ints, const RealMatrix& density);
    [[nodiscard]] std::size_t size() const { return points_.size(); }
    [[nodiscard]] std::vector<double> volumes() const;
    RealMatrix reverse(std::span<const double> adjoints, RealMatrix& gradient) const;

  private:
    IntegralView ints_;
    const RealMatrix& density_;
    BeckeGrid grid_;
    std::vector<GridPoint> points_;
    std::vector<NeutralAtom> neutral_;
    template <bool Reverse>
    void integrate(std::span<double> volumes, std::span<const double> adjoints, RealMatrix& gradient,
                   RealMatrix& potential) const;
};
} // namespace ATV::cpu::scf::internal
