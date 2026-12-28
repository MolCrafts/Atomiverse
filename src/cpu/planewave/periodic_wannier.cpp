/// @file cpu/planewave/periodic_wannier.cpp
/// @brief Multi-k Marzari–Vanderbilt MLWF on frozen PW \(V_\mathrm{eff}\).

#include "atomiverse/cpu/planewave/periodic_wannier.h"

#include "atomiverse/core/log.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/electronic/wannier_localization.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/internal/kpoint.h"
#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

namespace ATV {
namespace cpu {
namespace pw {

namespace {

using Cdouble = std::complex<double>;
constexpr Cdouble I{0.0, 1.0};
namespace electronic = cpu::electronic;
using linalg::CplxMatrix;

/// Fourier transform of a normalized Gaussian at τ [Å] on a G-sphere.
/// PW coefficients live in Bohr^{-1} G-space; convert consistently.
void gaussian_proj_coeffs(const internal::GVectorList& gv, double vol_bohr,
                          const std::array<double, 3>& tau_ang,
                          double alpha_ang, std::vector<Cdouble>& g) {
    // α_Bohr from α_Å: exp(-α_Å |r_Å|²) = exp(-α_Å a0² |r_B|²)
    // so α_B = α_Å * a0² with a0 = kBohrInAngstrom.
    const double a0 = units::kBohrInAngstrom;
    const double alpha_B = alpha_ang * a0 * a0;
    const double tau_B[3] = {tau_ang[0] / a0, tau_ang[1] / a0, tau_ang[2] / a0};
    // ⟨k+G|g⟩ ∝ Ω^{-1/2} (π/α)^{3/4} exp(-i q·τ) exp(-|q|²/(4α))
    const double pref =
        std::pow(units::pi / alpha_B, 0.75) / std::sqrt(vol_bohr);
    const int ng = gv.count();
    g.resize(static_cast<std::size_t>(ng));
    for (int ig = 0; ig < ng; ++ig) {
        // gv.g is G only; k is in gv.kvec; q = k+G [1/Bohr]
        const double qx = static_cast<double>(
            gv.kvec.x() + gv.g[static_cast<std::size_t>(ig)].x());
        const double qy = static_cast<double>(
            gv.kvec.y() + gv.g[static_cast<std::size_t>(ig)].y());
        const double qz = static_cast<double>(
            gv.kvec.z() + gv.g[static_cast<std::size_t>(ig)].z());
        const double q2 = qx * qx + qy * qy + qz * qz;
        const double phase = qx * tau_B[0] + qy * tau_B[1] + qz * tau_B[2];
        g[static_cast<std::size_t>(ig)] =
            pref * std::exp(-q2 / (4.0 * alpha_B)) * std::exp(-I * phase);
    }
}

/// Infer cubic a from fcc primitive cell (lattice-vector length * √2).
double cubic_a_from_cell(const Mat3& cell) {
    const double ax = static_cast<double>(cell(0, 0));
    const double ay = static_cast<double>(cell(1, 0));
    const double az = static_cast<double>(cell(2, 0));
    const double len = std::sqrt(ax * ax + ay * ay + az * az);
    return len * std::sqrt(2.0);
}

/// Marzari–Vanderbilt localization on precomputed NSCF coefficients.
electronic::WannierLocalization localize_channel(
    const std::vector<std::vector<std::complex<AccReal>>>& coef,
    const std::vector<internal::GVectorList>& gv_k,
    const electronic::WannierMesh& mesh, int n_wann, double vol_bohr,
    const std::vector<std::array<double, 3>>& trials, bool use_projection,
    double proj_alpha_ang, int max_iter, double tol, double step) {
    std::vector<CplxMatrix> links;
    links.reserve(mesh.links.size());
    for (const auto& link : mesh.links)
        links.push_back(internal::occupied_overlap(
            gv_k[link.from], coef[link.from], gv_k[link.to], coef[link.to],
            n_wann, link.umklapp));

    std::vector<CplxMatrix> gauge(mesh.n_kpts,
                                  CplxMatrix(xt::eye<Cdouble>(n_wann)));
    if (use_projection)
        for (int ik = 0; ik < mesh.n_kpts; ++ik) {
            const int ng = gv_k[ik].count();
            CplxMatrix projection =
                xt::zeros<Cdouble>({std::size_t(n_wann), std::size_t(n_wann)});
            std::vector<Cdouble> trial;
            for (int n = 0; n < n_wann; ++n) {
                gaussian_proj_coeffs(gv_k[ik], vol_bohr, trials[n],
                                     proj_alpha_ang, trial);
                for (int j = 0; j < n_wann; ++j)
                    for (int ig = 0; ig < ng; ++ig)
                        projection(j, n) +=
                            std::conj(Cdouble(coef[ik][j * ng + ig]))
                            * trial[ig];
            }
            gauge[ik] = electronic::unitary_from_projection(projection);
        }
    return electronic::localize_wannier(mesh, links, std::move(gauge), max_iter,
                                        tol, step);
}

/// Resolve projection trial centers for a manifold of size n_wann.
std::vector<std::array<double, 3>>
resolve_trials(const std::vector<std::array<double, 3>>& trial_centers,
               int n_wann, const cpu::Frame& frame, bool project) {
    if (!project && trial_centers.empty())
        return {};
    std::vector<std::array<double, 3>> trials = trial_centers;
    if (trials.empty()) {
        if (n_wann == 4 && frame.nlocal() == 2) {
            const double a = cubic_a_from_cell(frame.box.cell());
            const auto mids = diamond_bond_midpoints(a);
            trials.assign(mids.begin(), mids.end());
        } else {
            throw std::invalid_argument(
                "PeriodicWannier requires explicit trial_centers");
        }
    }
    if (static_cast<int>(trials.size()) != n_wann)
        throw std::invalid_argument(
            "PeriodicWannier::compute: trial_centers size must equal n_wann "
            "per spin channel");
    return trials;
}

} // namespace

// ── Public pure helpers ───────────────────────────────────────────────────

std::array<std::array<double, 3>, 4> diamond_bond_midpoints(double a_ang) {
    if (!(a_ang > 0.0))
        throw std::invalid_argument(
            "diamond_bond_midpoints: a_ang must be > 0");
    const double s = a_ang / 8.0;
    return {{{{s, s, s}}, {{s, -s, -s}}, {{-s, s, -s}}, {{-s, -s, s}}}};
}

// ── Main compute ──────────────────────────────────────────────────────────

PeriodicWannierResult PeriodicWannier::compute(const PW& method,
                                               const cpu::Frame& frame) const {
    if (units::needs_conversion(frame, "electronic")) {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    if (std::holds_alternative<ATV::pw::TS>(method.dispersion))
        throw std::invalid_argument("PeriodicWannier::compute: self-consistent "
                                    "TS dispersion is unsupported");
    if (method.smearing != ATV::electronic::Smearing::none)
        throw std::invalid_argument(
            "PeriodicWannier::compute: requires an insulator (no metallic "
            "smearing)");
    if (k_mesh < 1)
        throw std::invalid_argument(
            "PeriodicWannier::compute: k_mesh must be >= 1");
    if (max_iter < 0)
        throw std::invalid_argument(
            "PeriodicWannier::compute: max_iter must be >= 0");
    if (!(tol > 0.0))
        throw std::invalid_argument(
            "PeriodicWannier::compute: tol must be > 0");
    if (!(step > 0.0))
        throw std::invalid_argument(
            "PeriodicWannier::compute: step must be > 0");
    if (!(proj_alpha_ang > 0.0))
        throw std::invalid_argument(
            "PeriodicWannier::compute: proj_alpha_ang must be > 0");

    const auto kpoints =
        internal::generate_mp_mesh(k_mesh, k_mesh, k_mesh).kpoints;
    std::vector<std::array<double, 3>> k_frac;
    for (const auto& k : kpoints)
        k_frac.push_back({double(k[0]), double(k[1]), double(k[2])});
    const electronic::WannierMesh links(k_frac, k_mesh, frame.box.cell());

    const int n_elec =
        internal::assign_nc_species(frame, method.potentials).n_elec;
    if (n_elec < 1)
        throw std::invalid_argument(
            "PeriodicWannier::compute: empty occupied manifold");
    std::array<int, 2> n_occ{n_elec / 2, 0};
    if (method.spin_polarized)
        n_occ = internal::collinear_occupations(n_elec, method.multiplicity,
                                                "PeriodicWannier::compute");
    else
        internal::require_closed_shell(n_elec, "PeriodicWannier::compute");
    std::vector<std::array<double, 3>> trials[2];
    for (int s = 0; s < 2; ++s)
        if (n_occ[s] > 0)
            trials[s] =
                resolve_trials(trial_centers, n_occ[s], frame, use_projection);

    const auto ground = internal::solve_ground_state(frame, method);
    const auto& ions = ground.setup->ions;
    auto& ws = *ground.workspace;

    PeriodicWannierResult out;
    out.scf_iterations = ground.scf.iterations;
    out.scf_converged = ground.scf.converged;
    out.energy_ry = ground.scf.energy;
    out.n_wann = n_occ[0] + n_occ[1];
    if (method.spin_polarized) {
        out.n_wann_up = n_occ[0];
        out.n_wann_dn = n_occ[1];
    }
    out.converged = true;

    const auto mesh =
        internal::make_pw_k_mesh(ions, frame.box, method.ecut_ry, kpoints);
    for (std::size_t s = 0; s < ground.v_eff_r.size(); ++s) {
        if (n_occ[s] < 1)
            continue;
        ws.V_eff_r = ground.v_eff_r[s];
        internal::DavidsonSolver davidson(
            n_occ[s], internal::band_residual_target(method.tol), 50);
        davidson.prepare(ws);
        std::vector<std::vector<std::complex<AccReal>>> coef;
        for (std::size_t ik = 0; ik < mesh.gv_k.size(); ++ik) {
            ws.bind(mesh.point(ik));
            davidson.step(ws);
            coef.emplace_back(ws.wfc.begin(), ws.wfc.end());
        }

        const auto channel = localize_channel(
            coef, mesh.gv_k, links, n_occ[s],
            static_cast<double>(ions.vol_bohr), trials[s], use_projection,
            proj_alpha_ang, max_iter, tol, step);
        const auto& spread = channel.spread;
        out.centers.insert(out.centers.end(), spread.centers.begin(),
                           spread.centers.end());
        out.spreads.insert(out.spreads.end(), spread.spreads.begin(),
                           spread.spreads.end());
        if (method.spin_polarized)
            out.spin.insert(out.spin.end(), n_occ[s], static_cast<int>(s));
        out.invariant_spread += channel.invariant;
        out.total_spread += spread.total;
        out.total_spread_initial += channel.identity;
        out.iterations = std::max(out.iterations, channel.iterations);
        out.converged = out.converged && channel.converged;
        ATV_DEBUG_CAT("pw",
                      "mlwf spin={} n_occ={} Omega={:.6f} (init {:.6f}) "
                      "conv={} iters={}",
                      s, n_occ[s], spread.total, channel.identity,
                      channel.converged, channel.iterations);
    }
    return out;
}

} // namespace pw
} // namespace cpu
} // namespace ATV
