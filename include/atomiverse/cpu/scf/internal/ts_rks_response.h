#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{
class RKS;
namespace internal
{
class XcResponseKernel;

/// One post-SCF density adjoint for a closed-shell PBE determinant.
/// The reference and the method-owned integrals must outlive this object.
class TsRksResponse
{
  public:
    TsRksResponse(const SlaterDeterminant& det, IntegralView ints);

    /// Singlet (A+B) applied to rotations in a*n_occ+i order, in Hartree.
    [[nodiscard]] RealVector apply_lhs(const RealVector& rotations, const ExactJK& jk,
                                       const XcResponseKernel& kernel) const;

    /// Contract the symmetric AO potential dE_TS/dP [Ha] with the nuclear
    /// density derivatives. Returns a gradient [Ha/Bohr] in Frame order.
    [[nodiscard]] RealMatrix contract_density_response(const Frame& frame, const RKS& rks,
                                                       const RealMatrix& potential) const;

  private:
    const SlaterDeterminant& det_;
    IntegralView ints_;
    RealMatrix occupied_, virtuals_;
    RealVector gaps_;
};
} // namespace internal
} // namespace ATV::cpu::scf
