#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal
{

/// Indices within the separate virtual and occupied MO lists.
struct Transition
{
    int a, i;
    double gap; // Hartree
};

/// Ordered projection of one spin's rotation space.
class TransitionSpace
{
  public:
    enum class Empty
    {
        Reject,
        Allow
    };

    /// Select lowest occupied orbitals (CVS).
    TransitionSpace(const RealVector& occupied, const RealVector& virtuals, int n_core);
    /// Select inclusive orbital gaps in eV (REW).
    TransitionSpace(const RealVector& occupied, const RealVector& virtuals, double min_ev, double max_ev,
                    Empty empty = Empty::Reject);

    [[nodiscard]] std::span<const Transition> pairs() const { return pairs_; }

  private:
    std::vector<Transition> pairs_;
};

} // namespace ATV::cpu::scf::internal
