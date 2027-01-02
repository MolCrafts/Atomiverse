/// @file src/cpu/semiempirical/dftb2_spin.cpp
/// @brief DFTB2 shell resolution, spin constants and Hubbard parameters.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::cpu::semiempirical
{
void DFTB2::set_shell_resolved_scc(bool enabled)
{
    if (enabled && range_separation_)
        throw std::invalid_argument("LC-DFTB requires atomic SCC");
    if (enabled == shell_resolved_scc_)
        return;
    if (enabled && (sk_set_ != DftbSkSet::MioSketch || boundary_ != DftbBoundary::cluster || onsite_))
        throw std::invalid_argument("DFTB2: shell SCC requires a mio cluster without on-site correction");
    shell_resolved_scc_ = enabled;
    workspace_->spin_species.clear();
    reset_predictor();
    invalidate_results();
}

void DFTB2::set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved,
                     const std::array<double, 96>& u_eff)
{
    if (!std::ranges::all_of(u_eff, [](double u) { return u >= 0.0 && std::isfinite(u); }))
        throw std::invalid_argument("DFTB2: u_eff must be finite and >= 0 eV");
    const bool hubbard = std::ranges::any_of(u_eff, [](double u) { return u > 0.0; });
    if (range_separation_ && (hubbard || shell_resolved || !w_ha.empty()))
        throw std::invalid_argument("LC-DFTB does not support spin or u_eff");
    if (hubbard && solvation())
        throw std::invalid_argument("DFTB2: remove GBSA before setting u_eff");
    if (hubbard && !hubbard_correction_.empty())
        throw std::invalid_argument("DFTB2: remove the FLL correction before setting u_eff");
    if (hubbard && onsite_)
        throw std::invalid_argument("DFTB2: on-site correction is incompatible with u_eff");
    if (hubbard && (sk_set_ != DftbSkSet::MioSketch || electronic_temperature_ > 0))
        throw std::invalid_argument("DFTB2: u_eff needs MioSketch at 0 K");
    if (shell_resolved && electronic_temperature_ > 0 && multiplicity_ == 1)
        throw std::invalid_argument("DFTB2: shell-resolved spin above 0 K needs an open shell");
    if (shell_resolved && boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB2: shell-resolved spin needs boundary=cluster");
    workspace_->band_frame.reset();
    const auto same_spin = [](const auto& a, const auto& b) {
        return a.z == b.z && a.n_shell == b.n_shell && std::ranges::equal(a.w_ha[0], b.w_ha[0]) &&
               std::ranges::equal(a.w_ha[1], b.w_ha[1]);
    };
    if (u_eff_ != u_eff || shell_resolved_spin_ != shell_resolved || !std::ranges::equal(spin_w_ha_, w_ha, same_spin))
        invalidate_results();
    spin_w_ha_ = std::move(w_ha);
    shell_resolved_spin_ = shell_resolved;
    u_eff_ = u_eff;
    workspace_->spin_species.clear();
    reset_predictor();
}

bool DFTB2::has_hubbard_u() const
{
    return std::ranges::any_of(u_eff_, [](double u) { return u > 0.0; });
}

} // namespace ATV::cpu::semiempirical
