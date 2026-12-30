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

void RHF::set_symmetry(std::string group, std::map<std::string, int> irrep_electrons)
{
    auto symmetry = std::make_unique<internal::RhfSymmetry>(std::move(group), std::move(irrep_electrons));
    clear_symmetry();
    symmetry_ = std::move(symmetry);
}
void RHF::clear_symmetry()
{
    *has_result_sp_ = false;
    stages_stale_ = true;
    clear_density_history_();
    symmetry_.reset();
}
std::optional<std::string> RHF::symmetry_group() const
{
    if (!symmetry_)
        return std::nullopt;
    return symmetry_->group();
}
std::map<std::string, int> RHF::irrep_electrons() const
{
    return symmetry_ ? symmetry_->fixed() : internal::RhfSymmetry::Counts{};
}
const internal::RhfSymmetry& RHF::symmetry_result_() const
{
    if (!symmetry_ || !has_result() || !converged())
        throw std::logic_error("A converged symmetry RHF calculation is required");
    return *symmetry_;
}
std::map<std::string, int> RHF::irrep_populations() const { return symmetry_result_().populations(); }
std::vector<std::string> RHF::orbital_irreps() const { return symmetry_result_().labels(); }
RealMatrix RHF::irrep_projector(const std::string& name, bool occupied_only) const
{
    return symmetry_result_().projector(name, occupied_only, C_alpha_, S_);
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
