/// @file cpu/scf/rohf.cpp
/// @brief ROHF constructor defaults and occupation resolution. The nuclear
///        Hessian is `Hessian<ROHF>` (finite differences of analytic forces).
///        The shared driver loop lives in mean_field_method.cpp.

#include "atomiverse/cpu/scf/rohf.h"

#include <stdexcept>
#include <string>

namespace ATV::cpu::scf
{

ROHF::ROHF(BasisSet basis, int n_alpha, int n_beta, int charge) : MeanFieldMethod<ROHF>(basis, charge)
{
    spin_ = SpinType::RestrictedOpen;
    method_ = MeanFieldType::HF;
    set_electrons_("ROHF", n_alpha, n_beta, /*excess_alpha=*/true);
    set_init_guess(InitGuess::Hcore);
    set_damping(0.7);
    set_diis(6, 5);
    set_convergence(1e-8);
}

} // namespace ATV::cpu::scf
