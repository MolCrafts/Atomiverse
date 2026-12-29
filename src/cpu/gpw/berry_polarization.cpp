/// @file cpu/gpw/berry_polarization.cpp
/// @brief King–Smith–Vanderbilt Berry-phase polarization on GPW multi-k
///        RKS/UKS orbitals (string-mesh SCF + occupied MO link dets).

#include "atomiverse/cpu/gpw/berry_polarization.h"

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/berry_phase.h"
#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/internal/occupied_links.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ATV::cpu::gpw
{

namespace
{

// Even an empty spin manifold contributes a conduction edge. A missing
// empty band at any k would turn the indirect gap into an upper bound.
void scan_channel(electronic::BandEdges& edges, const std::vector<std::vector<double>>& levels,
                  const std::vector<linalg::CplxMatrix>& orbitals, std::size_t nk, int occ, int spin)
{
    if (levels.size() != nk || orbitals.size() != nk)
        throw std::runtime_error("BerryPolarization: missing k-point spectrum or orbitals");
    for (std::size_t k = 0; k < nk; ++k)
    {
        if (levels[k].size() <= static_cast<std::size_t>(occ))
            throw std::invalid_argument("BerryPolarization: need an empty band at every k point");
        if (orbitals[k].shape(1) != levels[k].size())
            throw std::runtime_error("BerryPolarization: incomplete Bloch orbitals");
    }
    edges.scan(levels, occ, spin);
}

/// Average phase of the strings of one occupied spin channel [rad].
double channel_phase(const internal::OccupiedLinks& links, const std::vector<linalg::CplxMatrix>& orbitals, int n_occ,
                     int k_string)
{
    if (n_occ < 1)
        return 0;
    std::vector<std::complex<double>> dets;
    for (const auto& overlap : links.overlaps(orbitals, n_occ))
        dets.push_back(electronic::determinant(overlap));
    std::vector<double> phases;
    const std::span all(dets);
    for (std::size_t s = 0; s < dets.size(); s += k_string)
        phases.push_back(electronic::phase_from_link_dets(all.subspan(s, k_string)));
    return electronic::average_string_phase(phases);
}

} // namespace

void BerryPolarization::set_strings(int k_perp, int k_string)
{
    if (k_perp < 1 || k_string < 2)
    {
        throw std::invalid_argument("gpw::BerryPolarization: needs k_perp >= 1 and k_string >= 2 (got " +
                                    std::to_string(k_perp) + ", " + std::to_string(k_string) + ")");
    }
    if (k_perp > std::numeric_limits<int>::max() / k_string / k_perp)
        throw std::invalid_argument("BerryPolarization: too many k points");
    k_perp_ = k_perp;
    k_string_ = k_string;
}

void BerryPolarization::set_directions(std::array<bool, 3> directions)
{
    if (std::ranges::none_of(directions, [](bool enabled) { return enabled; }))
        throw std::invalid_argument("BerryPolarization: select at least one direction");
    directions_ = directions;
}

std::vector<std::array<double, 3>> BerryPolarization::string_kpoints(int dir) const
{
    return electronic::string_kpoints(dir, k_perp_, k_string_);
}

BerryPolarizationResult BerryPolarization::compute(GpwDft& method, Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return compute(method, native); });
    if (method.smearing() != ATV::electronic::Smearing::none)
    {
        throw std::invalid_argument("BerryPolarization::compute: Berry-phase polarization requires "
                                    "an insulator (no metallic smearing)");
    }
    internal::GpwDftAccess::require_built(method, "gpw::BerryPolarization::compute");
    if (method.nonperiodic() || frame.box.periodic() != std::array{true, true, true})
        throw std::invalid_argument("BerryPolarization::compute: requires a periodic cell");
    const bool uks = method.is_uks();

    BerryPolarizationResult out;
    const int n_up = uks ? method.n_alpha() : method.n_occ();
    const int n_dn = uks ? method.n_beta() : 0;

    const auto cell = internal::cell_from_box(frame.box);
    std::vector<double> valences;
    for (const auto& atom : internal::GpwDftAccess::atoms_from_frame(method, frame))
    {
        valences.push_back(atom.z_val);
        for (int d = 0; d < 3; ++d)
        {
            const double f = atom.pos[d] / cell[d];
            if (!std::isfinite(f))
                throw std::invalid_argument("BerryPolarization: nonfinite fractional coordinate");
            out.p_ion_frac[d] += atom.z_val * (f - std::floor(f));
        }
    }
    if (std::accumulate(valences.begin(), valences.end(), 0.0) != (uks ? n_up + n_dn : 2 * n_up))
        throw std::invalid_argument("BerryPolarization: spin counts must give a neutral cell");

    // Equal axis counts give exactly the same uniformly weighted set. Solve
    // in the final direction's order and rotate only the integer link indices.
    const int last = directions_[2] ? 2 : (directions_[1] ? 1 : 0);
    int solved = -1;
    for (int dir = 0; dir < 3; ++dir)
    {
        if (!directions_[dir])
            continue;
        const int mesh_dir = k_perp_ == k_string_ ? last : dir;
        if (mesh_dir != solved)
        {
            const auto kf = string_kpoints(mesh_dir);
            method.set_k_points(
                ATV::electronic::KPointList{kf, std::vector<double>(kf.size(), 1.0 / static_cast<double>(kf.size()))});
            const auto& result = method.calc_energy(frame);
            internal::require_converged(result, method.max_iter());
            if (result.n_kpts != static_cast<int>(kf.size()) || result.k_frac != kf || !std::isfinite(result.energy_ha))
                throw std::runtime_error("BerryPolarization: incomplete string-mesh SCF result");

            // Separate meshes need not share a potential zero.
            electronic::BandEdges edges;
            scan_channel(edges, result.eps_k, result.C_k, kf.size(), n_up, 0);
            if (uks)
                scan_channel(edges, result.eps_k_beta, result.C_k_beta, kf.size(), n_dn, 1);
            if (!(edges.gap() > 2 * method.residual_tol()))
                throw std::invalid_argument("BerryPolarization: need a resolved positive indirect band gap");
            out.energy_ha = result.energy_ha;
            solved = mesh_dir;
        }

        const auto& res = method.last_result();
        const int nk = res.n_kpts;
        const auto index = [&](int point) {
            if (mesh_dir == dir)
                return point;
            std::array<int, 3> ijk{};
            ijk[dir] = point % k_string_;
            ijk[(dir + 2) % 3] = point / k_string_ % k_perp_;
            ijk[(dir + 1) % 3] = point / k_string_ / k_perp_;
            return (ijk[(mesh_dir + 1) % 3] * k_perp_ + ijk[(mesh_dir + 2) % 3]) * k_string_ + ijk[mesh_dir];
        };
        const auto& geometry = internal::GpwDftAccess::geometry(method);
        std::array<double, 3> b{};
        b[dir] = 2 * units::pi / (geometry.cell[dir] * k_string_);
        std::vector<internal::KpointLink> steps;
        steps.reserve(res.k_frac.size());
        for (int s = 0; s < nk; s += k_string_)
        {
            for (int j = 0; j < k_string_; ++j)
                steps.push_back({index(s + j), index(s + (j + 1) % k_string_), b});
        }
        const internal::OccupiedLinks links(geometry, res.k_frac, std::move(steps), method.eps_default());
        const double up = channel_phase(links, res.C_k, n_up, k_string_);
        const double down = uks ? channel_phase(links, res.C_k_beta, n_dn, k_string_) : up;
        ATV_DEBUG_CAT("gpw", "berry dir={} phi_up={:+.6f} phi_down={:+.6f}", dir, up, down);
        if (!std::isfinite(up) || !std::isfinite(down))
            throw std::runtime_error("BerryPolarization: nonfinite occupied phase");
        out.phase_alpha[dir] = up;
        out.phase_beta[dir] = down;
        out.phase_el[dir] = 0.5 * (up + down);
        out.p_el_frac[dir] = (up + down) / (2 * units::pi);
        out.computed[dir] = true;
    }

    out.scf_converged = true;
    out.quantum = electronic::polarization_quantum(valences, !uks);
    for (int d = 0; d < 3; ++d)
    {
        if (out.computed[d])
        {
            out.p_frac[d] = electronic::wrap_centered(out.p_ion_frac[d] + out.p_el_frac[d], out.quantum);
            // Orthorhombic: a_d lies along Cartesian d.
            out.dipole_e_ang[d] = out.p_frac[d] * cell[d] * units::kBohrInAngstrom;
        }
    }
    return out;
}

} // namespace ATV::cpu::gpw
