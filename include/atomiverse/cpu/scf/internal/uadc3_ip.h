#pragma once

#include "atomiverse/cpu/scf/adc.h"
#include <array>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
class SpinOrbitalIntegrals;

/// Non-Dyson IP effective Hamiltonian in the orthonormal 1h and unique 2h1p basis.
class Uadc3Ip
{
  public:
    using Vector = std::vector<double>;
    Uadc3Ip(const SpinOrbitalIntegrals& g, int occupied, const Vector& energies);
    [[nodiscard]] int dimension(int spin) const { return static_cast<int>(sectors_.at(spin).diagonal.size()); }
    [[nodiscard]] Vector apply(int spin, const Vector& x) const;
    [[nodiscard]] UIPADC3Result solve(int count) const;

  private:
    class Expansion;
    using Matrix = xt::xtensor<double, 2>;
    struct Panel
    {
        Matrix interaction;
        // Each signed one-based index maps a pair and spectator to a unique satellite.
        std::array<std::vector<int>, 2> index;
    };
    struct Sector
    {
        Matrix holes, coupling;
        Vector diagonal;
    };
    std::array<Panel, 3> hh_, ph_;
    std::array<Sector, 2> sectors_;
    mutable Vector input_, output_;
};
} // namespace ATV::cpu::scf::internal
