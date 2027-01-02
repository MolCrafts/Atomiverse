#include "dftb3_molecular.h"
#include "td_dftb.h"

#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical
{
TdDftbResult DFTB3::td_casida(const Frame& frame, int n_states, int n_occ_window, int n_virt_window,
                              TdDftbChannel channel) const
{
    if (multiplicity_ != 1)
        throw std::invalid_argument("DFTB3::td_casida requires a closed shell");
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3::td_casida requires a ThreeOb cluster");
    if (charge_ != 0)
        throw std::invalid_argument("DFTB3::td_casida requires a neutral cluster");
    if (electronic_temperature_ > 0.)
        throw std::invalid_argument("DFTB3::td_casida requires zero electronic temperature");
    if (channel != TdDftbChannel::singlet && channel != TdDftbChannel::triplet)
        throw std::invalid_argument("DFTB3::td_casida: select the singlet or triplet channel");
    if (channel == TdDftbChannel::triplet && spin_w_ha_.empty())
    {
        throw std::invalid_argument(
            "DFTB3::td_casida: triplets need spin constants, call set_spin with kDftbSpinConstantsPbeHa");
    }
    const auto& derivatives = require_derivatives_(frame);
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(whole);
    Molecular w(whole, nullptr, *this, false);
    TdDftbResult out;
    out.channel = channel;
    w.density.prepare_casida(out, n_states, n_occ_window, n_virt_window);
    w.solve(whole, *this, derivatives, nullptr);
    w.require_convergence();
    w.density.solve_casida(out, n_states, whole, w.q, *this);
    return out;
}

void internal::Dftb3Density::prepare_casida(TdDftbResult& out, int n_states, int n_occ_window, int n_virt_window)
{
    out.n_atoms = n;
    select_casida_pairs(out, n_states, occ, m, n_occ_window, n_virt_window);
    requested_columns = out.pair_virt.back() + 1;
}

void internal::Dftb3Density::solve_casida(TdDftbResult& out, int n_states, const Frame& whole,
                                          const std::vector<double>& q, const DFTB3& method) const
{
    if (filling && filling->active_columns() > occ)
        throw std::runtime_error("DFTB3::td_casida: non-positive orbital gap within the frontier tolerance");

    // Third order changes the reference orbitals in both channels. Only the
    // singlet couples to the curvature of the charge energy.
    std::vector<double> charge_ev;
    std::vector<double> spin_w_ev;
    if (out.channel == TdDftbChannel::singlet)
    {
        charge_ev = kernel.molecular_hessian(q);
        for (double& value : charge_ev)
            value *= units::kHartreeInEv;
    }
    else
    {
        collapse_spin_w_ev(method.spin_w_ha(), species, spin_w_ev);
    }
    const linalg::RealVector eps_ev = eps * units::kHartreeInEv;
    solve_real_casida(out, n_states, whole, offset, s, h, eps_ev, charge_ev, spin_w_ev);
}
} // namespace ATV::cpu::semiempirical
