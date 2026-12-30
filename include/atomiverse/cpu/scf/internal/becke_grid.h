/// @file
/// @brief Private tiled Becke grid construction and moving-weight response.
#pragma once

#include "atomiverse/cpu/scf/grid.h"
#include <array>
#include <cstddef>
#include <span>

namespace ATV::cpu::scf::lebedev
{
struct Point;
}

namespace ATV::cpu::scf::internal
{

// Exact angular rule for one shell. Unsupported point counts throw.
std::span<const lebedev::Point> lebedev_grid(int count);

// Geometry belongs to a call, rather than to any thread or global cache.
// Atomic quadrature templates are reused per element within raw_points().
class BeckeGrid
{
  public:
    BeckeGrid(const native::Atom* atoms, int natm, GridLevel level);

    // Untranslated, unpartitioned quadrature indexed by atomic number.
    using AtomicTemplates = std::array<std::vector<GridPoint>, 104>;
    [[nodiscard]] AtomicTemplates atomic_templates(int n_radial = 50, int n_angular = 110) const;

    // Includes every signed/zero point in parent/radial/Lebedev order.
    [[nodiscard]] std::vector<GridPoint> raw_points(int n_radial = 50, int n_angular = 110) const;

    // Point-major [point][atom][xyz], including signed volume and parent motion.
    // Optional normalized_weights is dimensionless, before signed volume.
    void response(const GridPoint* points, std::size_t count, double* dw, double* normalized_weights = nullptr) const;

    // Add sum_g energy[g] * d²weight[g] to a row-major nuclear Hessian.
    // dw is the signed first response for the same tile.
    void accumulate_curvature(std::span<const GridPoint> points, const double* energy, const double* dw,
                              double* hessian) const;

    struct Pair
    {
        int a, b;
        double distance, inverse, inverse3, adjustment;
        std::array<double, 3> delta;
    };
    [[nodiscard]] const std::vector<Pair>& pairs() const noexcept { return pairs_; }

  private:
    std::vector<native::Atom> atoms_;
    std::vector<Pair> pairs_;
    GridLevel level_;

    void partition(GridPoint* points, std::size_t count) const;
};

} // namespace ATV::cpu::scf::internal
