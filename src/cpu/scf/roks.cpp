/// @file cpu/scf/roks.cpp
/// @brief ROKS constructor defaults + occupation resolution. The shared
///        driver loop lives in mean_field_method.cpp (explicitly instantiated
///        there); the Roothaan effective-Fock coupling is the same
///        stages/rohf_couple_stage.h used by ROHF, driven by
///        SpinType::RestrictedOpen + MeanFieldType::KS.

#include "atomiverse/cpu/scf/roks.h"

#include <stdexcept>
#include <string>

namespace ATV
{
namespace cpu
{
namespace scf
{

ROKS::ROKS(BasisSet basis_in, int na, int nb, xc::XCType xc_in, int charge_in)
    : MeanFieldMethod<ROKS>(basis_in, charge_in), n_alpha(na), n_beta(nb), xc(xc_in)
{
    if (xc == xc::XCType::WB97M)
        throw std::invalid_argument("ROKS: WB97M requires RKS or UKS");
    spin_ = SpinType::RestrictedOpen;
    method_ = MeanFieldType::KS;
    xc_type_ = xc_in;
    init_guess = InitGuess::MINAO;
    damping_factor = 0.5;
    grid_level = GridLevel::Fine;
    diis_max_vectors = 6;
    diis_start_iter = 1;
    tol = 1e-8;
}
void ROKS::resolve_occupation(int)
{
    if (n_alpha < n_beta)
        throw std::invalid_argument("ROKS::calc_energy: n_alpha (" + std::to_string(n_alpha) + ") < n_beta (" +
                                    std::to_string(n_beta) +
                                    ") — ROKS defines the open shell as excess alpha electrons; "
                                    "swap the counts (no fallback).");
    xc_type_ = xc;
    n_alpha_ = n_alpha;
    n_beta_ = n_beta;
}

} // namespace scf
} // namespace cpu
} // namespace ATV
