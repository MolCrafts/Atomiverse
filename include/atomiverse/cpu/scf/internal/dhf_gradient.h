/// @brief Kinetically balanced Coulomb pairs and stationary point-nucleus derivatives.
#pragma once
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"

namespace ATV::cpu::scf::internal
{
/// The small-small block shares the differentiated pair expansion with the gradient.
class DhfSmall
{
  public:
    explicit DhfSmall(const IntegralView& ints);
    /// Add the SS|SS contribution in Cartesian spin AOs to J and K.
    void add(const ComplexMatrix& ss, ComplexMatrix& j, ComplexMatrix& k) const;

  private:
    struct Quartet
    {
        int a{}, b{}, c{}, d{};
        double g[4][4]{};
    };
    std::vector<Quartet> cache_;
};

/// Separate terms for fixed-density contractions, in Hartree/Bohr.
/// The positive metric contribution is subtracted from the Hamiltonian derivative.
struct DhfGradient
{
    RealMatrix core, metric, coulomb_exchange, nuclear;
    DhfGradient(const IntegralView& ints, const ComplexMatrix& density, const ComplexMatrix& weighted);
};
} // namespace ATV::cpu::scf::internal
