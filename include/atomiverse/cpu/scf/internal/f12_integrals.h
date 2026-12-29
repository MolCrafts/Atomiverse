#pragma once

#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include <array>
#include <vector>

namespace ATV::cpu::scf::internal
{
struct F12Value
{
    double slater, yukawa;
};

using F12Seeds = std::array<F12Value, 4 * kMaxLOrbital + 1>;

// Both operators without the common primitive Coulomb prefactor.
void f12_seeds(int order, double rho, double t, double zeta, F12Seeds& seeds);

// Sparse Cartesian-to-Hermite expansion, in the input shells' AO order.
class F12Pair
{
  public:
    F12Pair(const native::ShellBlock& a, const native::ShellBlock& b);
    [[nodiscard]] double schwarz() const { return schwarz_; }
    void block(const F12Pair& ket, double zeta, std::vector<F12Value>& out) const;

  private:
    struct Term
    {
        int index;
        double coefficient;
    };
    struct Product
    {
        double exponent;
        std::array<double, 3> center;
        std::vector<int> start;
        std::vector<Term> terms;
    };
    int order_, size_;
    double schwarz_ = 0.;
    std::vector<Product> products_;
};
} // namespace ATV::cpu::scf::internal
