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
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/kpoint.h"
#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/restricted_scf.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"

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
    using internal::DavidsonSolver;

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

    const int N = k_mesh;
    const int nk = N * N * N;
    std::vector<std::array<double, 3>> k_frac;
    for (const auto& k : internal::generate_mp_mesh(N, N, N).kpoints)
        k_frac.push_back({double(k[0]), double(k[1]), double(k[2])});
    const electronic::WannierMesh links(k_frac, N, frame.box.cell());

    // ── Collinear spin-polarized path ───────────────────────────────────
    if (method.spin_polarized) {
        if (method.multiplicity < 1)
            throw std::invalid_argument(
                "PeriodicWannier::compute: multiplicity must be >= 1 when "
                "spin_polarized");

        internal::PWSetup prob;
        internal::PWWorkspace ws;
        internal::setup_pw_problem(frame, method.potentials, method.ecut_ry,
                                   method.k_mesh, prob, ws, method.fft_grid,
                                   method.ecutrho_ry);
        auto& gv0 = prob.gv0;
        const int n_kpts_scf = static_cast<int>(prob.mesh.kg.kpoints.size());
        const int ng0 = gv0.count();
        const int n_elec = prob.ions.n_elec;
        const int mag = method.multiplicity - 1;
        if ((n_elec + mag) % 2 != 0 || mag > n_elec)
            throw std::invalid_argument(
                "PeriodicWannier::compute: n_elec and multiplicity have "
                "incompatible parity");
        const int n_alpha = (n_elec + mag) / 2;
        const int n_beta = (n_elec - mag) / 2;
        const int n_occ[2] = {n_alpha, n_beta};
        const int n_bands = std::max(std::max(n_alpha, n_beta), 1);
        if (n_alpha + n_beta < 1)
            throw std::invalid_argument(
                "PeriodicWannier::compute: empty occupied manifold");

        ws.mix_beta = AccReal(method.mix_beta);
        ws.pulay_depth = method.pulay_depth;
        ws.nspin = 2;
        const std::size_t ngs = static_cast<std::size_t>(ng0);
        ws.rho_spin_G.resize(2);
        ws.rho_spin_G_old.resize(2);
        ws.V_xc_spin_G.resize(2);
        for (int s = 0; s < 2; ++s) {
            ws.rho_spin_G[s].resize({ngs});
            ws.rho_spin_G_old[s].resize({ngs});
            ws.V_xc_spin_G[s].resize({ngs});
        }
        const AccReal fa =
            (n_elec > 0) ? AccReal(n_alpha) / AccReal(n_elec) : AccReal(0.5);
        const AccReal fb =
            (n_elec > 0) ? AccReal(n_beta) / AccReal(n_elec) : AccReal(0.5);
        for (int ig = 0; ig < ng0; ++ig) {
            ws.rho_spin_G[0][ig] = fa * ws.rho_G[ig];
            ws.rho_spin_G[1][ig] = fb * ws.rho_G[ig];
            ws.rho_spin_G_old[0][ig] = ws.rho_spin_G[0][ig];
            ws.rho_spin_G_old[1][ig] = ws.rho_spin_G[1][ig];
        }

        internal::PoissonSolver poisson;
        internal::XCBuilder xc(method.rounded_pw92);
        internal::VeffBuilder veff;
        internal::DensityBuilder density;
        DavidsonSolver davidson(n_bands,
                                internal::band_residual_target(method.tol), 40);
        xc.prepare(ws);
        veff.prepare(ws);
        density.prepare(ws);
        density.reset(ws);
        davidson.prepare(ws);

        int scf_iterations = 0;
        bool scf_ok = false;
        AccReal e_band_last = AccReal(0);
        for (int iter = 0; iter < method.max_iter; ++iter) {
            ++scf_iterations;
            for (int ig = 0; ig < ng0; ++ig)
                ws.rho_G[ig] = ws.rho_spin_G[0][ig] + ws.rho_spin_G[1][ig];
            poisson.step(ws);
            xc.step_spin(ws, method.xc);

            xt::xarray<std::complex<AccReal>> rho_out[2];
            e_band_last = AccReal(0);
            const auto saved_point = ws.point();
            for (int s = 0; s < 2; ++s) {
                for (int ig = 0; ig < ng0; ++ig)
                    ws.V_xc_G[ig] = ws.V_xc_spin_G[s][ig];
                veff.step(ws);
                density.begin(ws);
                for (int ik = 0; ik < n_kpts_scf; ++ik) {
                    ws.bind(prob.mesh.point(static_cast<std::size_t>(ik)));
                    davidson.step(ws);
                    const AccReal weight =
                        prob.mesh.kg.weights[static_cast<std::size_t>(ik)];
                    for (int b = 0; b < n_occ[s]; ++b)
                        e_band_last += weight * ws.eigenvalues[b];
                    density.accumulate_kpoint(ws, weight, n_occ[s], AccReal(1));
                    ws.bind(saved_point);
                }
                density.extract(ws, rho_out[s]);
            }
            for (int s = 0; s < 2; ++s) {
                for (int ig = 0; ig < ng0; ++ig) {
                    ws.rho_spin_G_old[s][ig] = ws.rho_spin_G[s][ig];
                    ws.rho_spin_G[s][ig] =
                        ws.rho_spin_G_old[s][ig]
                        + AccReal(method.mix_beta)
                              * (rho_out[s][ig] - ws.rho_spin_G_old[s][ig]);
                }
            }
            AccReal dr = 0;
            for (int ig = 0; ig < ng0; ++ig) {
                const auto old = ws.rho_G[ig];
                ws.rho_G[ig] = ws.rho_spin_G[0][ig] + ws.rho_spin_G[1][ig];
                const auto d = ws.rho_G[ig] - old;
                dr += d.real() * d.real() + d.imag() * d.imag();
            }
            if (std::sqrt(static_cast<double>(dr)) < method.tol) {
                scf_ok = true;
                break;
            }
        }

        // Freeze V_eff,σ from the mixed density.
        for (int ig = 0; ig < ng0; ++ig)
            ws.rho_G[ig] = ws.rho_spin_G[0][ig] + ws.rho_spin_G[1][ig];
        poisson.step(ws);
        xc.step_spin(ws, method.xc);
        std::vector<std::vector<AccReal>> veff_r(2);
        for (int s = 0; s < 2; ++s) {
            for (int ig = 0; ig < ng0; ++ig)
                ws.V_xc_G[ig] = ws.V_xc_spin_G[s][ig];
            veff.step(ws);
            veff_r[static_cast<std::size_t>(s)].assign(
                ws.V_eff_r.begin(), ws.V_eff_r.begin() + ws.nr);
        }

        PeriodicWannierResult out;
        out.scf_iterations = scf_iterations;
        out.scf_converged = scf_ok;
        // Density residual is the SCF gate; full E_tot assembly is not required
        // for MLWF centers (kept 0 rather than a partial band sum).
        (void)e_band_last;
        out.energy_ry = 0.0;
        out.n_wann_up = n_alpha;
        out.n_wann_dn = n_beta;
        out.n_wann = n_alpha + n_beta;
        out.converged = true;

        // MLWF k-mesh tables (shared geometry; V_eff swapped per spin).
        auto kg = internal::generate_mp_mesh(N, N, N);
        std::vector<Vec3> kvec;
        kvec.reserve(static_cast<std::size_t>(nk));
        for (const auto& kf : kg.kpoints)
            kvec.push_back(kf);
        const auto mesh = internal::make_pw_k_mesh(prob.ions, frame.box,
                                                   method.ecut_ry, kvec);

        for (int s = 0; s < 2; ++s) {
            if (n_occ[s] < 1)
                continue;
            // Bind frozen V_eff for this spin on the density grid.
            for (int i = 0; i < ws.nr; ++i)
                ws.V_eff_r[i] = veff_r[static_cast<std::size_t>(s)]
                                      [static_cast<std::size_t>(i)];

            DavidsonSolver dav_s(
                n_occ[s], internal::band_residual_target(method.tol), 50);
            dav_s.prepare(ws);
            std::vector<std::vector<std::complex<AccReal>>> coef(
                static_cast<std::size_t>(nk));
            const auto saved_point = ws.point();
            for (int ik = 0; ik < nk; ++ik) {
                ws.bind(mesh.point(static_cast<std::size_t>(ik)));
                dav_s.step(ws);
                auto& c = coef[static_cast<std::size_t>(ik)];
                c.resize(static_cast<std::size_t>(n_occ[s] * ws.n_g));
                for (int b = 0; b < n_occ[s]; ++b)
                    for (int ig = 0; ig < ws.n_g; ++ig)
                        c[static_cast<std::size_t>(b * ws.n_g + ig)] =
                            ws.wfc(b, ig);
            }
            ws.bind(saved_point);

            const auto trials =
                resolve_trials(trial_centers, n_occ[s], frame, use_projection);
            const auto ch = localize_channel(
                coef, mesh.gv_k, links, n_occ[s],
                static_cast<double>(prob.ions.vol_bohr), trials, use_projection,
                proj_alpha_ang, max_iter, tol, step);

            for (int i = 0; i < n_occ[s]; ++i) {
                out.centers.push_back(ch.spread.centers[i]);
                out.spreads.push_back(ch.spread.spreads[i]);
                out.spin.push_back(s);
            }
            out.invariant_spread += ch.invariant;
            out.total_spread += ch.spread.total;
            out.total_spread_initial += ch.identity;
            out.iterations = std::max(out.iterations, ch.iterations);
            out.converged = out.converged && ch.converged;
            ATV_DEBUG_CAT("pw",
                          "mlwf spin={} n_occ={} Omega={:.6f} (init {:.6f}) "
                          "conv={} iters={}",
                          s, n_occ[s], ch.spread.total, ch.identity,
                          ch.converged, ch.iterations);
        }
        return out;
    }

    // ── Restricted closed-shell path ────────────────────────────────────
    internal::PWSetup prob;
    internal::PWWorkspace ws;
    PWResult scf = internal::run_restricted_scf(frame, method, prob, ws);
    // Geometry-only corrections leave the occupied manifold unchanged.
    if (const auto* d2 = std::get_if<ATV::pw::D2>(&method.dispersion))
        internal::add_dispersion_energy(
            internal::periodic_d2(frame, *d2).energy_ha, scf);
    else if (const auto* d3 = std::get_if<ATV::pw::D3>(&method.dispersion))
        internal::add_dispersion_energy(
            internal::periodic_d3(frame, *d3).energy_ha, scf);
    const int n_wann = prob.n_bands;
    if (2 * n_wann != prob.ions.n_elec)
        throw std::invalid_argument(
            "PeriodicWannier requires fully occupied bands");
    if (n_wann < 1)
        throw std::invalid_argument(
            "PeriodicWannier::compute: empty occupied manifold");

    PeriodicWannierResult out;
    out.scf_iterations = scf.iterations;
    out.scf_converged = scf.converged;
    out.energy_ry = scf.energy;
    out.n_wann = n_wann;
    out.n_wann_up = 0;
    out.n_wann_dn = 0;

    const auto trials =
        resolve_trials(trial_centers, n_wann, frame, use_projection);

    auto kg = internal::generate_mp_mesh(N, N, N);
    std::vector<Vec3> kvec;
    kvec.reserve(static_cast<std::size_t>(nk));
    for (const auto& kf : kg.kpoints)
        kvec.push_back(kf);

    const auto mesh =
        internal::make_pw_k_mesh(prob.ions, frame.box, method.ecut_ry, kvec);

    std::vector<std::vector<std::complex<AccReal>>> coef(
        static_cast<std::size_t>(nk));
    DavidsonSolver davidson(n_wann, internal::band_residual_target(method.tol),
                            50);
    davidson.prepare(ws);
    const auto saved_point = ws.point();
    for (int ik = 0; ik < nk; ++ik) {
        ws.bind(mesh.point(static_cast<std::size_t>(ik)));

        davidson.step(ws);

        auto& c = coef[static_cast<std::size_t>(ik)];
        c.resize(static_cast<std::size_t>(n_wann * ws.n_g));
        for (int b = 0; b < n_wann; ++b)
            for (int ig = 0; ig < ws.n_g; ++ig)
                c[static_cast<std::size_t>(b * ws.n_g + ig)] = ws.wfc(b, ig);
    }
    ws.bind(saved_point);

    const auto ch = localize_channel(
        coef, mesh.gv_k, links, n_wann, static_cast<double>(prob.ions.vol_bohr),
        trials, use_projection, proj_alpha_ang, max_iter, tol, step);
    out.centers = ch.spread.centers;
    out.spreads = ch.spread.spreads;
    out.invariant_spread = ch.invariant;
    out.total_spread = ch.spread.total;
    out.total_spread_initial = ch.identity;
    out.iterations = ch.iterations;
    out.converged = ch.converged;

    ATV_DEBUG_CAT("pw",
                  "mlwf done: Omega={:.6f} (init {:.6f}) conv={} iters={}",
                  out.total_spread, out.total_spread_initial, out.converged,
                  out.iterations);
    return out;
}

} // namespace pw
} // namespace cpu
} // namespace ATV
