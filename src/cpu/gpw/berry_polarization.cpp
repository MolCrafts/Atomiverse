/// @file cpu/gpw/berry_polarization.cpp
/// @brief King–Smith–Vanderbilt Berry-phase polarization on GPW multi-k
///        RKS/UKS orbitals (string-mesh SCF + occupied MO link dets).

#include "atomiverse/cpu/gpw/berry_polarization.h"

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/berry_phase.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/internal/occupied_links.h"
#include "atomiverse/cpu/units/frame.h"

#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV {
namespace cpu {
namespace gpw {

namespace {

/// Average phase of the strings of one occupied spin channel [rad].
double channel_phase(const internal::OccupiedLinks& links,
                     const std::vector<linalg::CplxMatrix>& orbitals, int n_occ,
                     int k_string) {
    if (n_occ < 1)
        return 0;
    std::vector<std::complex<double>> dets;
    for (const auto& overlap : links.overlaps(orbitals, n_occ))
        dets.push_back(electronic::determinant(overlap));
    std::vector<double> phases;
    const std::span all(dets);
    for (std::size_t s = 0; s < dets.size(); s += k_string)
        phases.push_back(
            electronic::phase_from_link_dets(all.subspan(s, k_string)));
    return electronic::average_string_phase(phases);
}

} // namespace

std::vector<std::array<double, 3>>
BerryPolarization::string_kpoints(int dir) const {
    return electronic::string_kpoints(dir, k_perp, k_string);
}

BerryPolarizationResult BerryPolarization::compute(GpwDft& method,
                                                   Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return compute(method, native);
        });
    if (method.smearing != ATV::electronic::Smearing::none)
        throw std::invalid_argument(
            "BerryPolarization::compute: Berry-phase polarization requires "
            "an insulator (no metallic smearing)");
    if (k_perp < 1 || k_string < 2)
        throw std::invalid_argument(
            "BerryPolarization::compute: need k_perp >= 1 and k_string >= 2");
    if (method.nonperiodic)
        throw std::invalid_argument(
            "BerryPolarization::compute: requires a periodic cell");
    const bool uks = method.is_uks();
    if (!uks && method.n_occ < 1)
        throw std::invalid_argument(
            "BerryPolarization::compute: n_occ must be >= 1");
    if (uks && method.n_alpha + method.n_beta < 1)
        throw std::invalid_argument(
            "BerryPolarization::compute: n_alpha + n_beta must be >= 1");

    BerryPolarizationResult out;
    out.scf_converged = true;
    const int n_up = uks ? method.n_alpha : method.n_occ;
    const int n_dn = uks ? method.n_beta : 0;

    // Each direction solves its own physical k-mesh through the public method.
    for (int dir = 0; dir < 3; ++dir) {
        if (!directions[dir])
            continue;
        const auto kf = string_kpoints(dir);
        const int nk = static_cast<int>(kf.size());
        method.k_mesh[0] = method.k_mesh[1] = method.k_mesh[2] = 1;
        method.k_time_reversal = false;
        method.k_points = kf;
        method.k_point_weights.assign(kf.size(), 1.0 / nk);

        const GpwResult& res = method.calc_energy(frame);
        out.scf_converged = out.scf_converged && res.converged;
        out.energy_ha = res.e_total;
        if (!res.converged)
            ATV_WARN("BerryPolarization: SCF did not converge on string "
                     "mesh dir={}; continuing with last orbitals",
                     dir);
        if (res.n_kpts != nk || static_cast<int>(res.k_frac.size()) != nk)
            throw std::runtime_error(
                "BerryPolarization::compute: multi-k payload missing after "
                "string-mesh run");

        const auto& geometry = internal::GpwDftAccess::geometry(method);
        std::array<double, 3> b{};
        b[dir] = 2 * units::pi / (geometry.cell[dir] * k_string);
        std::vector<internal::KpointLink> steps;
        for (int s = 0; s < nk; s += k_string)
            for (int j = 0; j < k_string; ++j)
                steps.push_back({s + j, s + (j + 1) % k_string, b});
        const internal::OccupiedLinks links(
            geometry, res.k_frac, std::move(steps), method.eps_default);
        const double up = channel_phase(links, res.C_k, n_up, k_string);
        const double down =
            uks ? channel_phase(links, res.C_k_beta, n_dn, k_string) : up;
        ATV_DEBUG_CAT("gpw", "berry dir={} phi_up={:+.6f} phi_down={:+.6f}",
                      dir, up, down);
        out.phase_el[dir] = 0.5 * (up + down);
        out.p_el_frac[dir] = (up + down) / (2 * units::pi);
        out.computed[dir] = true;
    }

    const auto cell = internal::cell_from_box(frame.box);
    std::vector<double> valences;
    for (const auto& atom :
         internal::GpwDftAccess::atoms_from_frame(method, frame)) {
        valences.push_back(atom.z_val);
        for (int d = 0; d < 3; ++d) {
            const double f = atom.pos[d] / cell[d];
            out.p_ion_frac[d] += atom.z_val * (f - std::floor(f));
        }
    }
    const double quantum = electronic::polarization_quantum(valences, !uks);
    for (int d = 0; d < 3; ++d)
        if (out.computed[d]) {
            out.p_frac[d] = electronic::wrap_centered(
                out.p_ion_frac[d] + out.p_el_frac[d], quantum);
            // Orthorhombic: a_d lies along Cartesian d.
            out.dipole_e_ang[d] =
                out.p_frac[d] * cell[d] * units::kBohrInAngstrom;
        }
    return out;
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
