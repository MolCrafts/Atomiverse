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

// A worker owns the radial moments reused by its shell quartets.
// The returned unscaled moments are valid until the next lookup.
class F12SeedCache
{
  public:
    const F12Seeds& get(int order, double rho, double t, double zeta);

  private:
    struct Entry
    {
        double rho{}, t{}, zeta{};
        int order = -1;
        F12Seeds seeds{};
    };
    static constexpr int index_bits = 11;
    std::vector<Entry> entries_{1U << index_bits};
};

// Sparse Cartesian-to-Hermite expansion, in the input shells' AO order.
class F12Pair
{
  public:
    F12Pair(const native::ShellBlock& a, const native::ShellBlock& b);
    [[nodiscard]] double schwarz() const { return schwarz_; }
    void block(const F12Pair& ket, double zeta, F12SeedCache& cache, std::vector<F12Value>& out) const;

  private:
    struct Term
    {
        int index;
        double coefficient;
    };
    struct Product
    {
        double exponent = 0;
        std::array<double, 3> center{};
        std::vector<int> start;
        std::vector<Term> terms;
    };
    int order_, size_;
    double schwarz_ = 0.;
    std::vector<Product> products_;
};
} // namespace ATV::cpu::scf::internal
