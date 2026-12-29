/// @brief Dirac–Coulomb contractions with one differentiated pair at most.
#pragma once
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include <utility>

namespace ATV::cpu::scf::internal
{
class DhfJK
{
  public:
    DhfJK(const IntegralView& ints, ComplexMatrix u);
    /// Separate Hermitian Coulomb and exchange matrices for a four-component density.
    std::pair<ComplexMatrix, ComplexMatrix> compute(const ComplexMatrix& density) const;

  private:
    struct Mixed
    {
        int a, b, c, d;
        double s, x, y, z;
    };
    struct Derivative
    {
        native::ShellBlock raised, lowered;
        std::vector<double> coefficients;
    };
    void mixed_row(const ShellBlockPair& pair, std::vector<Mixed>& row) const;
    ComplexMatrix u_, cart_;
    ExactJK ll_;
    ShellBlockPairList pairs_;
    std::vector<Derivative> derivatives_;
    std::vector<ShellBlockPair> bra_;
    std::vector<std::vector<Mixed>> cache_;
};
} // namespace ATV::cpu::scf::internal
