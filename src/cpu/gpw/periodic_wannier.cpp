/// @file cpu/gpw/periodic_wannier.cpp
/// @brief Multi-k Marzari–Vanderbilt MLWF on frozen GPW Bloch orbitals.

#include "atomiverse/cpu/gpw/periodic_wannier.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/wannier_localization.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/internal/occupied_links.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::gpw
{

namespace
{

using Cdouble = std::complex<double>;
using linalg::CplxMatrix;

constexpr std::array<std::array<double, 3>, 4> diamond_sites{
    {{0, 0, 0}, {0.5, 0.5, 0.5}, {0.5, 0, 0.25}, {0, 0.5, 0.75}}};

/// Bloch-phased AO–Gaussian overlap
/// ⟨φ_μ^k | g_τ⟩ = Σ_T e^{i k·T} ⟨χ_μ | g_τ(·−T)⟩ [dimensionless].
///
/// g is an s-type normalized Gaussian at τ [Bohr]. Images of the trial
/// orbital carry the usual lattice phase so projection is k-dependent
/// (required for multi-k MV; phase-free real overlaps only match Γ).
Cdouble gaussian_ao_overlap_k(const GridBasisFunction& bf, const double tau_bohr[3], double alpha_B, const double L[3],
                              const int m[3], const std::array<double, 3>& k_frac)
{
    // g0(r) = (2α/π)^{3/4} exp(-α |r-τ|²)
    GridPrimitive g0;
    g0.alpha = alpha_B;
    g0.center[0] = tau_bohr[0];
    g0.center[1] = tau_bohr[1];
    g0.center[2] = tau_bohr[2];
    g0.l[0] = g0.l[1] = g0.l[2] = 0;
    g0.coeff = std::pow(2.0 * alpha_B / units::pi, 0.75);

    if (bf.empty())
        return Cdouble{0, 0};

    const double* ac = bf[0].center;
    // Compact projector: image shell limited by m[]; also skip far images.
    const double reach = 10.0;
    const double reach2 = reach * reach;
    Cdouble s{0, 0};
    for (const auto& [t, T] : lattice_images(m, L))
    {
        const double dx = ac[0] - (tau_bohr[0] + T[0]);
        const double dy = ac[1] - (tau_bohr[1] + T[1]);
        const double dz = ac[2] - (tau_bohr[2] + T[2]);
        if (dx * dx + dy * dy + dz * dz > reach2)
            continue;
        GridPrimitive g = g0;
        for (int d = 0; d < 3; ++d)
            g.center[d] += T[d];
        double local = 0.0;
        for (const auto& pa : bf)
            local += prim_overlap(pa, g);
        const double arg = 2 * units::pi * (k_frac[0] * t[0] + k_frac[1] * t[1] + k_frac[2] * t[2]);
        s += Cdouble{std::cos(arg), std::sin(arg)} * local;
    }
    return s;
}

/// Unitary start U(k) from Gaussians at the trial centres.
std::vector<CplxMatrix> projection_gauge(const internal::GpwGeometry& geometry,
                                         const std::vector<std::array<double, 3>>& k_frac,
                                         const std::vector<CplxMatrix>& orbitals,
                                         const std::vector<std::array<double, 3>>& trials, double alpha_ang)
{
    const double a0 = units::kBohrInAngstrom;
    const auto& basis = geometry.ao.basis;
    const std::size_t n = trials.size();
    int images[3];
    pair_image_counts(geometry.cell.data(), true, 10.0, images);
    std::vector<CplxMatrix> gauge;
    gauge.reserve(orbitals.size());
    for (std::size_t ik = 0; ik < orbitals.size(); ++ik)
    {
        auto trial = CplxMatrix::from_shape({basis.size(), n});
        for (std::size_t w = 0; w < n; ++w)
        {
            const double center[3] = {trials[w][0] / a0, trials[w][1] / a0, trials[w][2] / a0};
            for (std::size_t mu = 0; mu < basis.size(); ++mu)
            {
                trial(mu, w) = gaussian_ao_overlap_k(basis[mu], center, alpha_ang * a0 * a0, geometry.cell.data(),
                                                     images, k_frac[ik]);
            }
        }
        gauge.push_back(electronic::unitary_from_projection(
            linalg::c_dagger_mul(internal::occupied_columns(orbitals[ik], static_cast<int>(n)), trial)));
    }
    return gauge;
}

/// Trial centres of one channel [Å]: the caller's, or the bond midpoints of the
/// four-atom diamond cell.
std::vector<std::array<double, 3>> resolve_trials(const std::vector<std::array<double, 3>>& trial_centers, int n_wann,
                                                  const internal::GpwGeometry& geometry)
{
    if (trial_centers.empty() && n_wann == 8 && geometry.atoms.size() == 4)
    {
        const auto& cell = geometry.cell;
        constexpr double tolerance = 1e-6; // fractional coordinates and edge ratios
        const auto present = [&](const auto& site) {
            return std::ranges::any_of(geometry.atoms, [&](const auto& atom) {
                for (int d = 0; d < 3; ++d)
                {
                    if (std::abs(std::remainder(atom.pos[d] / cell[d] - site[d], 1.0)) > tolerance)
                        return false;
                }
                return atom.z == geometry.atoms.front().z;
            });
        };
        if (std::abs(cell[0] / cell[2] - 1 / std::numbers::sqrt2) <= tolerance &&
            std::abs(cell[1] / cell[2] - 1 / std::numbers::sqrt2) <= tolerance &&
            std::ranges::all_of(diamond_sites, present))
        {
            const auto mids = diamond_bct_bond_midpoints(cell[2] * units::kBohrInAngstrom);
            return {mids.begin(), mids.end()};
        }
    }
    if (static_cast<int>(trial_centers.size()) != n_wann)
    {
        throw std::invalid_argument("PeriodicWannier::compute: give one trial centre per Wannier "
                                    "function of each spin channel, or start from the bands "
                                    "with set_projection(std::nullopt)");
    }
    return trial_centers;
}

} // namespace

// ── Public pure helpers ───────────────────────────────────────────────────

std::array<std::array<double, 3>, 8> diamond_bct_bond_midpoints(double a_ang)
{
    if (!(a_ang > 0.0))
        throw std::invalid_argument("diamond_bct_bond_midpoints: a_ang must be > 0");
    const double at = a_ang / std::numbers::sqrt2;
    const double L[3] = {at, at, a_ang};
    auto atoms = diamond_sites;
    for (auto& site : atoms)
    {
        for (int d = 0; d < 3; ++d)
            site[d] *= L[d];
    }
    const double bond = a_ang * std::numbers::sqrt3 / 4.0;
    const double bond2_lo = (bond * 0.98) * (bond * 0.98);
    const double bond2_hi = (bond * 1.02) * (bond * 1.02);

    // Each bond joins the sublattices {0, 1} and {2, 3}.
    std::vector<std::array<double, 3>> mids;
    mids.reserve(8);
    constexpr int kNearest[3] = {1, 1, 1};
    const std::vector<LatticeImage> images = lattice_images(kNearest, L);
    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 2; j < 4; ++j)
        {
            for (const LatticeImage& image : images)
            {
                std::array<double, 3> bond_vector{};
                double d2 = 0.0;
                for (std::size_t d = 0; d < 3; ++d)
                {
                    bond_vector[d] = atoms[j][d] + image.shift[d] - atoms[i][d];
                    d2 += bond_vector[d] * bond_vector[d];
                }
                if (d2 < bond2_lo || d2 > bond2_hi)
                    continue;
                auto& mid = mids.emplace_back();
                for (std::size_t d = 0; d < 3; ++d)
                {
                    mid[d] = atoms[i][d] + 0.5 * bond_vector[d];
                    mid[d] -= L[d] * std::floor(mid[d] / L[d]);
                }
            }
        }
    }
    if (mids.size() != 8)
    {
        throw std::runtime_error("diamond_bct_bond_midpoints: expected 8 unique bonds, got " +
                                 std::to_string(mids.size()));
    }
    std::array<std::array<double, 3>, 8> out{};
    std::ranges::copy(mids, out.begin());
    return out;
}

// ── Main compute ──────────────────────────────────────────────────────────

void PeriodicWannier::set_k_points(const ATV::electronic::MonkhorstPack& mesh)
{
    (void)mesh.validate();
    if (std::ranges::any_of(mesh.mesh, [](int points) { return points < 2; }))
        throw std::invalid_argument("gpw::PeriodicWannier: every axis of the k mesh needs at least 2 points");
    if (mesh.time_reversal)
    {
        throw std::invalid_argument("gpw::PeriodicWannier: the localization needs every k point; set "
                                    "time_reversal = false in the mesh");
    }
    k_points_ = mesh;
}

void PeriodicWannier::set_convergence(double tol)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument("gpw::PeriodicWannier: tol must be finite and > 0");
    tol_ = tol;
}

void PeriodicWannier::set_max_iter(int max_iter)
{
    if (max_iter < 0)
    {
        throw std::invalid_argument("gpw::PeriodicWannier: max_iter must be >= 0 (got " + std::to_string(max_iter) +
                                    ")");
    }
    max_iter_ = max_iter;
}

void PeriodicWannier::set_step(double step)
{
    if (!(step > 0) || !std::isfinite(step))
        throw std::invalid_argument("gpw::PeriodicWannier: step must be finite and > 0");
    step_ = step;
}

void PeriodicWannier::set_projection(std::optional<electronic::GaussianProjection> projection)
{
    if (projection && (!(projection->alpha_ang > 0) || !std::isfinite(projection->alpha_ang)))
        throw std::invalid_argument("gpw::PeriodicWannier: the projection alpha_ang must be finite and > 0");
    if (projection)
    {
        for (const auto& center : projection->centers)
        {
            if (!std::ranges::all_of(center, [](double x) { return std::isfinite(x); }))
                throw std::invalid_argument("gpw::PeriodicWannier: projection centers must be finite");
        }
    }
    projection_ = std::move(projection);
}

PeriodicWannierResult PeriodicWannier::compute(GpwDft& method, Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return compute(method, native); });
    if (method.smearing() != ATV::electronic::Smearing::none)
    {
        throw std::invalid_argument("PeriodicWannier::compute: requires an insulator (no metallic "
                                    "smearing)");
    }
    internal::GpwDftAccess::require_built(method, "gpw::PeriodicWannier::compute");
    const bool uks = method.is_uks();
    if (method.nonperiodic())
        throw std::invalid_argument("PeriodicWannier::compute: requires a periodic cell");

    method.set_k_points(k_points_);

    const GpwResult& res = method.calc_energy(frame);
    internal::require_converged(res, method.max_iter());

    const int n_up = uks ? method.n_alpha() : method.n_occ();
    const auto n_down = uks ? std::optional{method.n_beta()} : std::nullopt;
    internal::require_isolated_manifold(res, n_up, n_down, std::max(method.tol(), method.residual_tol()));
    return internal::localize_occupied(*this, internal::GpwDftAccess::geometry(method), res, n_up, n_down,
                                       method.eps_default());
}

PeriodicWannierResult internal::localize_occupied(const PeriodicWannier& wannier, const GpwGeometry& geometry,
                                                  const GpwResult& res, int n_up, std::optional<int> n_down,
                                                  double screen)
{
    PeriodicWannierResult out;
    out.scf_converged = res.converged;
    out.energy_ha = res.energy_ha;
    const bool uks = n_down.has_value();
    const int n_dn = n_down.value_or(0);
    const double a0 = units::kBohrInAngstrom;
    Mat3 cell;
    for (int d = 0; d < 3; ++d)
        cell(d, d) = geometry.cell[d] * a0;
    const electronic::WannierMesh mesh(res.k_frac, wannier.k_points().mesh, cell);
    std::vector<internal::KpointLink> steps;
    steps.reserve(mesh.links.size());
    for (const auto& link : mesh.links)
    {
        const auto& b = mesh.star[link.star].b_cart;
        steps.push_back({link.from, link.to, {b[0] * a0, b[1] * a0, b[2] * a0}});
    }
    const internal::OccupiedLinks links(geometry, res.k_frac, std::move(steps), screen);

    out.converged = true;
    out.n_wann_up = uks ? n_up : 0;
    out.n_wann_dn = uks ? n_dn : 0;
    out.n_wann = n_up + n_dn;
    for (int s = 0; s < (uks ? 2 : 1); ++s)
    {
        const int n = s == 0 ? n_up : n_dn;
        if (n < 1)
            continue;
        const auto& orbitals = s == 0 ? res.C_k : res.C_k_beta;
        auto gauge = std::vector<CplxMatrix>(res.n_kpts, CplxMatrix(xt::eye<Cdouble>(n)));
        if (const auto& projection = wannier.projection())
        {
            gauge = projection_gauge(geometry, res.k_frac, orbitals, resolve_trials(projection->centers, n, geometry),
                                     projection->alpha_ang);
        }
        const auto channel = electronic::localize_wannier(mesh, links.overlaps(orbitals, n), std::move(gauge),
                                                          wannier.max_iter(), wannier.tol(), wannier.step());
        for (int w = 0; w < n; ++w)
        {
            out.centers.push_back(channel.spread.centers[w]);
            out.spreads.push_back(channel.spread.spreads[w]);
            if (uks)
                out.spin.push_back(s);
        }
        out.total_spread += channel.spread.total;
        out.total_spread_initial += channel.identity;
        out.iterations = std::max(out.iterations, channel.iterations);
        out.converged = out.converged && channel.converged;
    }
    return out;
}

} // namespace ATV::cpu::gpw
