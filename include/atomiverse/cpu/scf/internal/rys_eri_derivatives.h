#pragma once

#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rys_eri.h"

namespace ATV::cpu::scf::native::internal
{

struct PrimitivePair
{
    double exponent, center[3], coefficient, alpha[2];
};

/// @brief Gaussian products and derivative bounds for a fixed shell-pair list.
class RysDerivativePairs
{
  public:
    /// @param shells Geometry in Bohr, which must outlive this workspace.
    explicit RysDerivativePairs(const ShellBlockPairList& shells);

    /// @brief Accumulate bare Coulomb ERI derivatives in the original Cartesian AO order.
    /// @param left Bra pair index.
    /// @param right Ket pair index.
    /// @param out_a Zeroed axis-major derivative block for A, in Hartree/Bohr.
    /// @param out_b Zeroed axis-major derivative block for B, in Hartree/Bohr.
    /// @param out_c Zeroed axis-major derivative block for C, in Hartree/Bohr.
    void accumulate_abc(int left, int right, double* out_a, double* out_b, double* out_c) const;

  private:
    struct Product
    {
        PrimitivePair pair;
        double bound;
    };
    const ShellBlockPairList& shells_;
    std::vector<std::vector<Product>> products_;
};

} // namespace ATV::cpu::scf::native::internal
