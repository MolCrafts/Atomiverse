#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/dynamics/internal/gauss_stream.h"

namespace ATV::cpu::path::internal
{

// Local PILE (Ceriotti et al., JCP 133, 124104, Sec. II.C).
class LocalPile
{
  public:
    struct Transition
    {
        double damping, noise;
        [[nodiscard]] double apply(double velocity, double gaussian) const
        {
            return damping * velocity + noise * gaussian;
        }
    };

    LocalPile(int beads, std::size_t width, double mass, double thermal_energy, double spring, double dt, double tau,
              std::uint64_t seed);
    void half_step(std::span<double> velocities);

    [[nodiscard]] const std::vector<Transition>& modes() const { return modes_; }

  private:
    std::vector<Transition> modes_;
    static constexpr std::size_t batch = 1024;
    std::size_t width_, batches_;
    std::vector<md::internal::GaussStream> streams_;
};

} // namespace ATV::cpu::path::internal
