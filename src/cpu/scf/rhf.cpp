/// @file cpu/scf/rhf.cpp
/// @brief RHF constructor defaults and occupation resolution. The shared
///        driver loop lives in mean_field_method.cpp. Seeger–Pople stability
///        is `Stability<RHF>` (`response.cpp`), not a method here.

#include "atomiverse/cpu/scf/rhf.h"

#include <utility>

namespace ATV::cpu::scf
{

RHF::RHF(BasisSet basis_in, int charge_in, double tol_in, int max_iter_in) : MeanFieldMethod<RHF>(basis_in, charge_in)
{
    spin_ = SpinType::Restricted;
    method_ = MeanFieldType::HF;
    set_convergence(tol_in);
    set_max_iter(max_iter_in);
}

RealMatrix RHF::initial_density(const Frame& frame, RealMatrix* overlap) const
{
    RHF start{basis_, charge_};
    start.cold_start_(*this, frame, overlap);
    return std::move(start.P_alpha_);
}

void RHF::set_convergence(double tol, std::optional<double> residual, std::optional<double> density)
{
    if (density && (!(*density > 0) || !std::isfinite(*density)))
        throw std::invalid_argument("RHF::set_convergence: density must be finite and > 0");
    MeanFieldMethod::set_convergence(tol, residual);
    density_tol_ = density;
}

void RHF::resolve_occupation(int n_electrons)
{
    n_alpha_ = n_electrons / 2;
    n_beta_ = n_electrons / 2;
}

} // namespace ATV::cpu::scf
