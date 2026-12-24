/// @file cpu/potentials/pair_morse.h
/// @brief Morse-style pair potential — V = D(1 − e^{−α(r − r₀)})² (CPU).
#pragma once

#include <string>

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV {
namespace cpu {

/// @brief Morse pair potential: `V(r) = D · (1 − exp(−α(r − r₀)))²`.
///
/// `D`  — well depth [eV].
/// `α`  — width parameter [Å⁻¹].
/// `r₀` — equilibrium distance [Å].
/// Cutoff is shifted (potential goes to zero at `cutoff`, no force tail).
class PairMorse : public Pair {
  public:
    /// @param D       Well depth [eV].
    /// @param alpha   Width parameter [Å⁻¹].
    /// @param r0      Equilibrium bond length [Å].
    /// @param cutoff  Pair cutoff [Å].
    PairMorse(double D, double alpha, double r0, double cutoff);

    std::string name() const override { return "morse"; }

    /// @brief Use a covering half list when available or all owned pairs.
    const NeighborConsumer* as_neighbor_consumer() const final {
        return nullptr;
    }

    /// @brief Forget the walk's cached row partition.
    void build(const BuildContext&) override { loop_.reset(); }

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    potentials::internal::MorseKernel law_;
    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace cpu
} // namespace ATV
