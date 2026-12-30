#pragma once

#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu::bias
{

/// @brief Dimensionless sum of smooth contacts between groups 1 and 2 of atoms.group_mask.
/// HarmonicBias supplies a half neighbor list. Each distinct unordered pair counts once.
class CoordinationCV final : public NeighborConsumer
{
  public:
    /// @brief Switch from unit weight to zero with a quintic polynomial.
    /// @param switch_distance End of the unit plateau [run length], nonnegative.
    /// @param cutoff End of the switch [run length], greater than switch_distance.
    CoordinationCV(double switch_distance, double cutoff);

    /// @return End of the unit plateau [run length].
    [[nodiscard]] double switch_distance() const { return onset_; }
    /// @return End of the switch [run length].
    [[nodiscard]] double cutoff() const { return cutoff_; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }

  private:
    friend class HarmonicBias;
    struct Partial
    {
        double value{};
        md::Voigt6 strain;
    };
    void prepare(const Frame& frame, std::vector<double>& gradient);
    double evaluate(const LaunchContext& ctx, double* gradient, md::Voigt6* strain);

    double onset_;
    double cutoff_;
    double inverse_width_ = 0;
    std::vector<Partial> partials_;
};

} // namespace ATV::cpu::bias
