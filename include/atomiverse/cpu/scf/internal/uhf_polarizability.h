#pragma once

#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <array>

namespace ATV::cpu::scf::internal
{
/// Static, real UHF response in the independent occupied–virtual rotations.
/// The reference integrals and the exact Coulomb engine must outlive the solve.
class UhfPolarizability
{
  public:
    UhfPolarizability(const SlaterDeterminant& det, IntegralView pack, const ExactJK& jk);
    /// Apply the orbital Hessian [Ha] to packed directions (spin, virtual, occupied).
    [[nodiscard]] RealVector apply(const RealVector& rotations) const;
    /// Dipole by field tensor [a.u.] for Cartesian first moments [Bohr].
    [[nodiscard]] xt::xtensor<double, 2> solve(const MultipoleIntegrals& moments) const;

  private:
    IntegralView pack_;
    const ExactJK& jk_;
    std::array<RealMatrix, 2> occ_, virt_;
    RealVector gaps_;
};
} // namespace ATV::cpu::scf::internal
