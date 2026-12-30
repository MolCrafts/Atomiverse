#pragma once

#include <array>
#include <vector>

namespace ATV::cpu::scf::internal
{
// Pu et al., Phys. Rev. Research 5, 013036 (2023). One immutable angular
// quadrature per calculation, shared by all spatial grid workers.
class MulticollinearPbe
{
  public:
    // Rows n, mx, my, mz. Columns value, dx, dy, dz in atomic units.
    using Fields = std::array<std::array<double, 4>, 4>;
    struct Point
    {
        double energy_density; // Ha / bohr^3
        Fields potential;      // derivatives with respect to Fields
    };

    explicit MulticollinearPbe(int spin_samples);
    [[nodiscard]] int spin_samples() const { return 2 * static_cast<int>(directions_.size()); }
    [[nodiscard]] Point evaluate(const Fields& fields) const;

  private:
    struct Direction
    {
        std::array<double, 3> axis;
        double weight;
    };
    std::vector<Direction> directions_;
};
} // namespace ATV::cpu::scf::internal
