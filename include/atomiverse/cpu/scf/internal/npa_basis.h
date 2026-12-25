#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <vector>

#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal {

// One group per (atom,l). Each radial shell lists working AO indices
// in magnetic (or Cartesian component) order, independent of storage order.
struct NpaGroup {
    int atom, l, core, minimal;
    std::vector<std::vector<int>> radial;
};

struct NpaBasis {
    std::vector<int> species;
    std::vector<NpaGroup> groups;
    int dimension = 0;
    bool spherical = false;

    static const RealMatrix& angular_weights(int l);
    NpaGroup& add_group(int atom, int l, int z);
    static void validate_columns(Frame& frame);
    static void publish(Frame& frame, const std::vector<int>& species,
                        const std::vector<std::array<double, 2>>& values,
                        int electrons, int charge, int polarization);
    void update(const IntegralView& ints);
    // Per-atom alpha and beta electron counts.
    std::vector<std::array<double, 2>>
    populations(const RealMatrix& overlap, const SlaterDeterminant& det) const;
};
} // namespace ATV::cpu::scf::internal
