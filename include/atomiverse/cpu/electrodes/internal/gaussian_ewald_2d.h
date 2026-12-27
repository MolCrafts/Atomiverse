#pragma once
#include <array>
#include <vector>

namespace ATV::cpu::electrodes::internal {

/// Parry kernel in reciprocal length, before Coulomb and charge factors.
struct SlabPair {
    double value = 0;
    std::array<double, 3> force{};
    std::array<double, 6> virial{};
};

class GaussianEwald2D {
  public:
    using Position = std::array<double, 3>;
    GaussianEwald2D(double lx, double ly, double alpha, double cutoff,
                    double accuracy, double min_eta);
    // Width zero denotes a point. Only the point self term excludes the origin.
    SlabPair pair(Position i, Position j, double ei, double ej,
                  bool self) const;

  private:
    struct Mode {
        double x, y, g, gaussian;
    };
    std::vector<Mode> modes_;
    double lx_, ly_, a_, radius_, weight_;
    int nx_, ny_;
};
} // namespace ATV::cpu::electrodes::internal
