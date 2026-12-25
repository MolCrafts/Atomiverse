/// @file
/// @brief Private tiled Becke grid construction and moving-weight response.
/// Transplanted from PySCF 2.15.1 dft/gen_grid.py (gen_atomic_grids),
/// lib/dft/grid_basis.c (VXCgen_grid), and grad/rks.py (grids_response_becke).
/// Copyright 2014-2022 The PySCF Developers. Apache-2.0.
#pragma once

#include "atomiverse/cpu/scf/grid.h"
#include <array>
#include <cstddef>

namespace ATV::cpu::scf::internal {

// Geometry belongs to a call, rather than to any thread or global cache.
// Atomic quadrature templates are reused per element within raw_points().
class BeckeGrid {
  public:
    BeckeGrid(const native::Atom* atoms, int natm, GridLevel level);

    // Untranslated, unpartitioned quadrature indexed by atomic number.
    using AtomicTemplates = std::array<std::vector<GridPoint>, 87>;
    AtomicTemplates atomic_templates(int n_radial = 50,
                                     int n_angular = 110) const;

    // Includes every signed/zero point in parent/radial/Lebedev order.
    std::vector<GridPoint> raw_points(int n_radial = 50,
                                      int n_angular = 110) const;

    // Point-major [point][atom][xyz], including signed volume and parent motion.
    // Optional normalized_weights is dimensionless, before signed volume.
    void response(const GridPoint* points, std::size_t count, double* dw,
                  double* normalized_weights = nullptr) const;

    struct Pair {
        int a, b;
        double distance, inverse, inverse3, adjustment;
        std::array<double, 3> delta;
    };
    const std::vector<Pair>& pairs() const noexcept { return pairs_; }

  private:
    std::vector<native::Atom> atoms_;
    std::vector<Pair> pairs_;
    GridLevel level_;

    void partition(GridPoint* points, std::size_t count) const;
};

} // namespace ATV::cpu::scf::internal
