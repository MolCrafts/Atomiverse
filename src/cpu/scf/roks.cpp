/// @file cpu/scf/roks.cpp
/// @brief ROKS constructor defaults + occupation resolution. The shared
///        driver loop lives in mean_field_method.cpp (explicitly instantiated
///        there); the Roothaan effective-Fock coupling is the same
///        stages/rohf_couple_stage.h used by ROHF, driven by
///        SpinType::RestrictedOpen + MeanFieldType::KS.

#include "atomiverse/cpu/scf/roks.h"

#include <stdexcept>
#include <string>

namespace ATV::cpu::scf
{

ROKS::ROKS(BasisSet basis, int n_alpha, int n_beta, xc::XCType xc, int charge) : MeanFieldMethod<ROKS>(basis, charge)
{
    if (xc::internal::requires_tau(xc))
        throw std::invalid_argument("ROKS: a functional with tau requires RKS or UKS");
    if (xc == xc::XCType::WB97X)
        throw std::invalid_argument("ROKS: WB97X requires RKS or UKS");
    spin_ = SpinType::RestrictedOpen;
    method_ = MeanFieldType::KS;
    xc_type_ = xc;
    set_electrons_("ROKS", n_alpha, n_beta, /*excess_alpha=*/true);
    set_damping(0.5);
    set_diis(6);
    set_convergence(1e-8);
}

} // namespace ATV::cpu::scf
