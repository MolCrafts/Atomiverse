#include "dftb3_molecular.h"
#include "td_dftb.h"

#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical
{
TdDftbResult DFTB3::td_casida(const Frame& frame, int n_states, int n_occ_window, int n_virt_window) const
{
    if (multiplicity_ != 1)
        throw std::invalid_argument("DFTB3::td_casida requires a closed shell");
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3::td_casida requires a ThreeOb cluster");
    if (charge_ != 0)
        throw std::invalid_argument("DFTB3::td_casida requires a neutral cluster");
    if (electronic_temperature_ > 0.)
        throw std::invalid_argument("DFTB3::td_casida requires zero electronic temperature");
    const auto& derivatives = require_derivatives_(frame);
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(whole);
    Molecular w(whole, nullptr, *this, false);
    auto& density = w.density;
    TdDftbResult out;
    out.n_atoms = density.n;
    internal::select_casida_pairs(out, n_states, density.occ, density.m, n_occ_window, n_virt_window);
    density.requested_columns = out.pair_virt.back() + 1;
    w.solve(whole, *this, derivatives, nullptr);
    w.require_convergence();
    if (density.filling && density.filling->active_columns() > density.occ)
        throw std::runtime_error("DFTB3::td_casida: non-positive orbital gap within the frontier tolerance");
    auto kernel = density.kernel.molecular_hessian(w.q);
    for (double& value : kernel)
        value *= units::kHartreeInEv;
    const linalg::RealVector eps_ev = density.eps * units::kHartreeInEv;
    internal::solve_real_casida(out, n_states, whole, density.offset, density.s, density.h, eps_ev, kernel);
    return out;
}
} // namespace ATV::cpu::semiempirical
