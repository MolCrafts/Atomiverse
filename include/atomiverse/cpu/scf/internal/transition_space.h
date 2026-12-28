#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal {

/// Indices within the separate virtual and occupied MO lists.
struct Transition {
    int a, i;
    double gap; // Hartree
};

/// Ordered projection of a restricted determinant's rotation space.
class TransitionSpace {
  public:
    /// Select lowest occupied orbitals (CVS).
    TransitionSpace(const RealVector& occupied, const RealVector& virtuals,
                    int n_core);
    /// Select inclusive orbital gaps in eV (REW).
    TransitionSpace(const RealVector& occupied, const RealVector& virtuals,
                    double min_ev, double max_ev);

    std::span<const Transition> pairs() const { return pairs_; }

  private:
    std::vector<Transition> pairs_;
};

} // namespace ATV::cpu::scf::internal
