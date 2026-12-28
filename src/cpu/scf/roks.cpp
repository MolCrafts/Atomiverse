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

ROKS::ROKS(BasisSet basis_in, int na, int nb, xc::XCType xc_in, int charge_in)
    : MeanFieldMethod<ROKS>(basis_in, charge_in)
{
    if (xc_in == xc::XCType::WB97M)
        throw std::invalid_argument("ROKS: WB97M requires RKS or UKS");
    spin_ = SpinType::RestrictedOpen;
    method_ = MeanFieldType::KS;
    xc_type_ = xc_in;
    set_electrons_("ROKS", na, nb, /*excess_alpha=*/true);
    set_damping(0.5);
    set_grid(GridLevel::Fine);
    set_diis(6);
    set_convergence(1e-8);
}

} // namespace ATV::cpu::scf
