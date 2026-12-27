#include "atomiverse/cpu/units/frame.h"
/// @file cpu/planewave/bands_dos.cpp
/// @brief Band structure / DOS post-processing on frozen PW \(V_\mathrm{eff}\).

#include "atomiverse/cpu/planewave/bands_dos.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/kpoint.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/restricted_scf.h"
#include "atomiverse/cpu/planewave/internal/scf_loop.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/electronic/smearing.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace ATV {
namespace cpu {
namespace pw {

namespace {

Vec3 arr_to_vec(const std::array<double, 3>& a) {
    return {static_cast<AccReal>(a[0]), static_cast<AccReal>(a[1]),
            static_cast<AccReal>(a[2])};
}

std::array<double, 3> vec_to_arr(const Vec3& v) {
    return {static_cast<double>(v[0]), static_cast<double>(v[1]),
            static_cast<double>(v[2])};
}

/// Diagonalize `n_bands` states at every k on the requested mesh (NSCF).
void nscf_evals_ry(const internal::PWKMesh& mesh,
                   const internal::PWWorkspace& frozen, int n_bands,
                   double dav_tol, BandsResult& out,
                   const xt::xarray<AccReal>* alpha = nullptr) {
    using namespace internal;
    const int n_kpts = static_cast<int>(mesh.kg.kpoints.size());
    out.eigenvalues_ry.resize(n_kpts);
    if (alpha)
        out.eigenvalues_beta_ry.resize(n_kpts);
    // Limit replicated scratch to about 1 GiB, always allowing one solve.
    // Two 8-band-block Davidson bases, Ritz and residual vectors, projected
    // matrices and FFT grids dominate the worker's peak storage.
    std::size_t ng = 0;
    for (const auto& modes : mesh.gv_k)
        ng = std::max(ng, static_cast<std::size_t>(modes.count()));
    // Allow one wider solve when the requested edge splits a cluster.
    // Bound the extra Ritz vectors to one eighth of the block (rounded up).
    const std::size_t nb = n_bands;
    const auto wide = nb + (nb + 7) / 8;
    const auto bytes =
        sizeof(std::complex<AccReal>)
        * (20 * ng * wide + 4 * 64 * wide * wide + 8 * std::size_t(frozen.nr));
    const int affordable = static_cast<int>((1ULL << 30) / bytes);
    const int workers =
        std::max(1, std::min({n_kpts, device::max_team(), affordable}));
    std::vector<std::exception_ptr> failures(workers);
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1)
#endif
    for (int worker = 0; worker < workers; ++worker) {
        try {
            PWWorkspace ws;
            ws.fft_nx = frozen.fft_nx;
            ws.fft_ny = frozen.fft_ny;
            ws.fft_nz = frozen.fft_nz;
            ws.nr = frozen.nr;
            ws.omega = frozen.omega;
            ws.atom_pos_bohr = frozen.atom_pos_bohr;
            ws.V_eff_r = frozen.V_eff_r;
            xt::xarray<AccReal> other;
            if (alpha)
                other = *alpha;
            ws.fft =
                std::make_unique<FFTPlan3D>(ws.fft_nx, ws.fft_ny, ws.fft_nz);
            // Empty states of a split spin manifold can require more expansions
            // than occupied SCF bands. Converged pairs still exit immediately.
            DavidsonSolver davidson(n_bands, final_band_solve_target(dav_tol),
                                    100);
            FFTWBuffer<fftw_complex> work(static_cast<std::size_t>(ws.nr));
            std::vector<std::complex<AccReal>> hpsi;
            davidson.prepare(ws);

            const auto certified = [&]() {
                for (int b = 0; b < n_bands; ++b) {
                    // A stalled Davidson expansion can return before reaching its
                    // target. Certify each Ritz pair before discarding the orbitals.
                    const auto* c =
                        ws.wfc.data() + static_cast<std::size_t>(b) * ws.n_g;
                    pw_apply_h(ws, c, hpsi.data(), work.data());
                    AccReal residual2 = 0, norm2 = 0;
                    for (int g = 0; g < ws.n_g; ++g) {
                        residual2 +=
                            std::norm(hpsi[g] - ws.eigenvalues[b] * c[g]);
                        norm2 += std::norm(c[g]);
                    }
                    if (!(std::abs(norm2 - 1) <= 1e-8))
                        throw std::runtime_error(
                            "PW NSCF: unnormalized orbital");
                    if (!std::isfinite(residual2))
                        throw std::runtime_error(
                            "PW NSCF: nonfinite band residual");
                    if (!(residual2 <= dav_tol * dav_tol))
                        return false;
                }
                return true;
            };

            const auto solve = [&](std::vector<double>& row) {
                davidson.step(ws);
                if (!certified()) {
                    // Restarts at a near-degenerate edge can repeatedly discard
                    // needed partners. Retain extra states on this k point only,
                    // without changing the frozen potential or returned spectrum.
                    if (ws.n_g == n_bands)
                        throw std::runtime_error(
                            "PW NSCF: unconverged band residual");
                    const int count =
                        static_cast<int>(std::min<std::size_t>(wide, ws.n_g));
                    DavidsonSolver wider(count,
                                         final_band_solve_target(dav_tol), 100);
                    wider.prepare(ws);
                    wider.step(ws);
                    if (!certified())
                        throw std::runtime_error(
                            "PW NSCF: unconverged band residual");
                }

                row.resize(nb);
                for (int b = 0; b < n_bands; ++b) {
                    // Davidson eigenvalues are Hartree; report Ry.
                    const double e_ha = static_cast<double>(ws.eigenvalues[b]);
                    row[static_cast<std::size_t>(b)] =
                        e_ha / qe_units::rydberg_to_hartree;
                }
            };

            for (int ik = worker; ik < n_kpts; ik += workers) {
                ws.bind(mesh.point(static_cast<std::size_t>(ik)));
                if (ws.n_g < n_bands)
                    throw std::invalid_argument(
                        "PW NSCF: fewer plane waves than requested bands");
                hpsi.resize(ws.n_g);

                // Equal sphere sizes do not imply equal bases at different k.
                ws.wfc.resize({std::size_t(0)});
                // Both spins share this k basis. Keep the alpha Ritz vectors
                // alongside Davidson's independent seeds for the beta solve.
                if (alpha)
                    std::swap(ws.V_eff_r, other);
                solve(out.eigenvalues_ry[ik]);
                if (alpha) {
                    std::swap(ws.V_eff_r, other);
                    solve(out.eigenvalues_beta_ry[ik]);
                }
            }

        } catch (...) {
            failures[worker] = std::current_exception();
        }
    }
    for (const auto& failure : failures)
        if (failure)
            std::rethrow_exception(failure);
}

std::vector<Vec3> lerp_segment(const Vec3& a, const Vec3& b, int n_seg,
                               bool include_start) {
    // n_seg samples along the segment; include_start controls whether `a`
    // is emitted (false when chaining segments that share the join).
    std::vector<Vec3> pts;
    if (n_seg < 2)
        n_seg = 2;
    const int start = include_start ? 0 : 1;
    for (int i = start; i < n_seg; ++i) {
        const AccReal t = AccReal(i) / AccReal(n_seg - 1);
        pts.push_back({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                       a[2] + t * (b[2] - a[2])});
    }
    return pts;
}

/// Gap from collinear fixed-occupation spectrum (joint α/β VBM–CBM).
double gap_from_spin_spectrum(const std::vector<std::vector<double>>& evals_a,
                              const std::vector<std::vector<double>>& evals_b,
                              int n_occ_a, int n_occ_b, double& e_vbm,
                              double& e_cbm, int& vbm_k, int& cbm_k, int& vbm_b,
                              int& cbm_b, int& vbm_spin, int& cbm_spin) {
    if (evals_a.empty() || evals_b.empty())
        throw std::invalid_argument("gap_from_spin_spectrum: empty spectrum");
    if (evals_a.size() != evals_b.size())
        throw std::invalid_argument(
            "gap_from_spin_spectrum: spin channel k-count mismatch");
    if (n_occ_a < 0 || n_occ_b < 0)
        throw std::invalid_argument("gap_from_spin_spectrum: n_occ < 0");

    e_vbm = -1e300;
    e_cbm = 1e300;
    vbm_k = cbm_k = 0;
    vbm_b = cbm_b = 0;
    vbm_spin = cbm_spin = 0;
    bool have_vbm = false;
    bool have_cbm = false;

    const auto scan = [&](const std::vector<std::vector<double>>& evals,
                          int n_occ, int spin) {
        for (std::size_t ik = 0; ik < evals.size(); ++ik) {
            const int nb = static_cast<int>(evals[ik].size());
            if (n_occ > 0) {
                if (nb < n_occ)
                    throw std::invalid_argument(
                        "gap_from_spin_spectrum: band count < n_occ");
                const double v = evals[ik][static_cast<std::size_t>(n_occ - 1)];
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite band edge");
                if (!have_vbm || v > e_vbm) {
                    e_vbm = v;
                    vbm_k = static_cast<int>(ik);
                    vbm_b = n_occ - 1;
                    vbm_spin = spin;
                    have_vbm = true;
                }
            }
            if (nb > n_occ) {
                const double c = evals[ik][static_cast<std::size_t>(n_occ)];
                if (!std::isfinite(c))
                    throw std::invalid_argument("Nonfinite band edge");
                if (!have_cbm || c < e_cbm) {
                    e_cbm = c;
                    cbm_k = static_cast<int>(ik);
                    cbm_b = n_occ;
                    cbm_spin = spin;
                    have_cbm = true;
                }
            }
        }
    };
    scan(evals_a, n_occ_a, 0);
    scan(evals_b, n_occ_b, 1);
    if (!have_vbm || !have_cbm)
        throw std::invalid_argument(
            "gap_from_spin_spectrum: need occupied and empty states");
    return e_cbm - e_vbm;
}

} // namespace

double gap_from_spectrum(const std::vector<std::vector<double>>& evals,
                         int n_occ, double& e_vbm, double& e_cbm, int& vbm_k,
                         int& cbm_k, int& vbm_b, int& cbm_b) {
    if (evals.empty())
        throw std::invalid_argument("gap_from_spectrum: empty spectrum");
    if (n_occ < 1)
        throw std::invalid_argument("gap_from_spectrum: n_occ < 1");
    const int n_bands = static_cast<int>(evals[0].size());
    if (n_bands < n_occ + 1)
        throw std::invalid_argument("gap_from_spectrum: need at least one "
                                    "empty band (n_bands > n_occ)");

    e_vbm = -1e300;
    e_cbm = 1e300;
    vbm_k = cbm_k = 0;
    vbm_b = n_occ - 1;
    cbm_b = n_occ;

    for (std::size_t ik = 0; ik < evals.size(); ++ik) {
        if (static_cast<int>(evals[ik].size()) < n_occ + 1)
            throw std::invalid_argument(
                "gap_from_spectrum: inconsistent band count");
        const double v = evals[ik][static_cast<std::size_t>(n_occ - 1)];
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite band edge");
        const double c = evals[ik][static_cast<std::size_t>(n_occ)];
        if (!std::isfinite(c))
            throw std::invalid_argument("Nonfinite band edge");
        if (v > e_vbm) {
            e_vbm = v;
            vbm_k = static_cast<int>(ik);
            vbm_b = n_occ - 1;
        }
        if (c < e_cbm) {
            e_cbm = c;
            cbm_k = static_cast<int>(ik);
            cbm_b = n_occ;
        }
    }
    return e_cbm - e_vbm;
}

void gaussian_dos(const std::vector<double>& evals,
                  const std::vector<double>& weights, double e_min,
                  double e_max, int n_bins, double sigma,
                  std::vector<double>& energy, std::vector<double>& dos,
                  double spin_degeneracy) {
    if (evals.size() != weights.size())
        throw std::invalid_argument(
            "gaussian_dos: evals/weights size mismatch");
    if (n_bins < 2)
        throw std::invalid_argument("gaussian_dos: n_bins < 2");
    if (!(sigma > 0.0))
        throw std::invalid_argument("gaussian_dos: sigma must be > 0");
    if (!(e_max > e_min))
        throw std::invalid_argument("gaussian_dos: need e_max > e_min");
    if (!(spin_degeneracy > 0.0))
        throw std::invalid_argument(
            "gaussian_dos: spin_degeneracy must be > 0");

    energy.resize(static_cast<std::size_t>(n_bins));
    dos.assign(static_cast<std::size_t>(n_bins), 0.0);
    const double de = (e_max - e_min) / static_cast<double>(n_bins - 1);
    const double pref =
        spin_degeneracy / (std::sqrt(2.0 * 3.14159265358979323846) * sigma);
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);

    // Each bin sums all states in input order, including Gaussian tails.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (evals.size() * n_bins >= 32768)
#endif
    for (int i = 0; i < n_bins; ++i) {
        energy[i] = e_min + de * static_cast<double>(i);
        double sum = 0;
        for (std::size_t n = 0; n < evals.size(); ++n) {
            const double x = energy[i] - evals[n];
            sum += weights[n] * pref * std::exp(-x * x * inv_2s2);
        }
        dos[i] = sum;
    }
}

double integrate_dos_to(const std::vector<double>& energy,
                        const std::vector<double>& dos, double e_cut) {
    if (energy.size() != dos.size())
        throw std::invalid_argument(
            "integrate_dos_to: energy/dos size mismatch");
    if (energy.size() < 2)
        throw std::invalid_argument("integrate_dos_to: need >= 2 bins");

    const double de =
        (energy.back() - energy.front())
        / static_cast<double>(static_cast<int>(energy.size()) - 1);
    double integ = 0;
    for (std::size_t i = 0; i + 1 < energy.size(); ++i) {
        if (energy[i] > e_cut)
            break;
        const double e1 = energy[i];
        const double e2 = energy[i + 1];
        const double d1 = dos[i];
        const double d2 = dos[i + 1];
        if (e2 <= e_cut) {
            integ += 0.5 * (d1 + d2) * de;
        } else {
            const double t = (e_cut - e1) / (e2 - e1);
            const double d_c = d1 + t * (d2 - d1);
            integ += 0.5 * (d1 + d_c) * (e_cut - e1);
            break;
        }
    }
    return integ;
}

void Bands::set_diamond_path(int n_seg) {
    if (n_seg < 2)
        n_seg = 2;
    // Standard FCC primitive reciprocal path (crystal coordinates).
    const Vec3 G{0, 0, 0};
    const Vec3 X{0.5, 0.0, 0.5};
    const Vec3 W{0.5, 0.25, 0.75};
    const Vec3 L{0.5, 0.5, 0.5};
    const Vec3 K{0.375, 0.375, 0.75};

    std::vector<Vec3> path;
    auto append = [&](const Vec3& a, const Vec3& b, bool include_start) {
        auto seg = lerp_segment(a, b, n_seg, include_start);
        path.insert(path.end(), seg.begin(), seg.end());
    };
    append(G, X, true);
    append(X, W, false);
    append(W, L, false);
    append(L, G, false);
    append(G, K, false);

    kfrac.clear();
    kfrac.reserve(path.size());
    for (const auto& p : path)
        kfrac.push_back(vec_to_arr(p));
}

BandsResult Bands::compute(const PW& method, const cpu::Frame& frame) const {
    if (units::needs_conversion(frame, "electronic")) {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    if (n_bands < 2)
        throw std::invalid_argument("Bands::compute: n_bands must be >= 2");

    const bool use_smear = (method.smearing != ATV::electronic::Smearing::none);
    if (use_smear && !(method.degauss > 0.0))
        throw std::invalid_argument("Bands::compute: degauss must be > 0 [Ry] "
                                    "when smearing is enabled");

    std::vector<std::array<double, 3>> path = kfrac;
    if (path.empty()) {
        Bands tmp;
        tmp.set_diamond_path(4);
        path = tmp.kfrac;
    }

    std::vector<Vec3> kvec;
    kvec.reserve(path.size());
    for (const auto& k : path)
        kvec.push_back(arr_to_vec(k));

    BandsResult out;
    out.kfrac = path;

    if (!method.spin_polarized) {
        // The provider fixes the electron count before band-count admission.
        const int n_elec_est =
            internal::assign_nc_species(frame, method.potentials).n_elec;
        if (!use_smear)
            internal::require_closed_shell(n_elec_est, "Bands::compute");

        const int n_valence_est = std::max((n_elec_est + 1) / 2, 1);
        if (n_bands < n_valence_est)
            throw std::invalid_argument(
                "Bands::compute: n_bands must be >= ceil(n_e/2)");

        internal::PWSetup prob;
        internal::PWWorkspace ws;
        PWResult scf{};
        int n_occ = n_valence_est;
        if (use_smear) {
            // Metallic SCF: fractional occupations; empty states for μ.
            // NSCF output size must never change the SCF occupations.
            const int n_scf_bands =
                n_valence_est + std::max(method.extra_bands, 0);
            internal::PoissonSolver poisson;
            internal::XCBuilder xc;
            internal::VeffBuilder veff;
            internal::DensityBuilder density;
            internal::DavidsonSolver davidson(
                n_scf_bands, internal::band_residual_target(method.tol), 40);
            scf = internal::run_scf_smear_restricted(
                frame, method, prob, ws, poisson, xc, veff, density, davidson,
                n_scf_bands, "bands");
            // The last density mix follows the last SCF Hamiltonian build.
            poisson.step(ws);
            xc.step(ws, method.xc);
            veff.step(ws);
            n_occ = std::max((prob.ions.n_elec + 1) / 2, 1);
            out.e_fermi_ry = scf.e_fermi;
        } else {
            scf = internal::run_restricted_scf(frame, method, prob, ws);
            n_occ = prob.n_bands; // n_e / 2
            if (n_bands < n_occ)
                throw std::invalid_argument(
                    "Bands::compute: n_bands must be >= occupied band count");
            out.e_fermi_ry = 0;
        }

        const auto mesh = internal::make_pw_k_mesh(prob.ions, frame.box,
                                                   method.ecut_ry, kvec);

        out.nspin = 1;
        out.magnetization = 0;
        out.scf_converged = scf.converged;
        out.energy_ry = scf.energy;
        nscf_evals_ry(mesh, ws, n_bands,
                      internal::band_residual_target(method.tol), out);

        if (n_bands > n_occ) {
            out.gap_ry = gap_from_spectrum(
                out.eigenvalues_ry, n_occ, out.e_vbm_ry, out.e_cbm_ry,
                out.vbm_k, out.cbm_k, out.vbm_band, out.cbm_band);
        }
        out.vbm_spin = 0;
        out.cbm_spin = 0;
        return out;
    }

    // ── Collinear spin-polarized bands (fixed occ or metallic smear) ──
    if (method.multiplicity < 1)
        throw std::invalid_argument(
            "Bands::compute: multiplicity must be >= 1 when spin_polarized");

    // Count the admitted provider valence electrons.
    const int n_elec =
        internal::assign_nc_species(frame, method.potentials).n_elec;

    const int mag = method.multiplicity - 1;
    if ((n_elec + mag) % 2 != 0 || mag > n_elec)
        throw std::invalid_argument(
            "Bands::compute: n_elec and multiplicity have incompatible parity");
    // Integer-fill seed occupations (gap reporting; under smear M is free).
    int n_alpha = (n_elec + mag) / 2;
    int n_beta = (n_elec - mag) / 2;
    const int n_bands_dav = std::max(std::max(n_alpha, n_beta), 1);
    if (n_bands < n_bands_dav)
        throw std::invalid_argument(
            "Bands::compute: n_bands must be >= max(N_alpha, N_beta)");

    internal::PWSetup prob;
    internal::PWWorkspace ws;
    PWResult scf{};
    if (use_smear) {
        scf = internal::run_collinear_smear_scf(frame, method, prob, ws);
        out.e_fermi_ry = scf.e_fermi;
    } else {
        scf = internal::run_collinear_scf(frame, method, prob, ws, n_alpha,
                                          n_beta);
        out.e_fermi_ry = 0;
    }
    out.scf_converged = scf.converged;
    out.energy_ry = scf.energy;
    ATV_INFO("[pw] collinear bands SCF iterations={} converged={}",
             scf.iterations, scf.converged);
    out.nspin = 2;
    out.magnetization = scf.magnetization;

    const auto mesh =
        internal::make_pw_k_mesh(prob.ions, frame.box, method.ecut_ry, kvec);
    internal::VeffBuilder veff;
    veff.prepare(ws);
    xt::xarray<AccReal> alpha;
    for (int s = 0; s < 2; ++s) {
        std::copy_n(ws.V_xc_spin_G[s].begin(), prob.gv0.count(),
                    ws.V_xc_G.begin());
        veff.step(ws);
        if (s == 0)
            std::swap(alpha, ws.V_eff_r);
    }
    nscf_evals_ry(mesh, ws, n_bands, internal::band_residual_target(method.tol),
                  out, &alpha);

    // Integer-fill gap from multiplicity seed (gapped Si under mild FD).
    if (n_bands > std::min(n_alpha, n_beta)) {
        out.gap_ry = gap_from_spin_spectrum(
            out.eigenvalues_ry, out.eigenvalues_beta_ry, n_alpha, n_beta,
            out.e_vbm_ry, out.e_cbm_ry, out.vbm_k, out.cbm_k, out.vbm_band,
            out.cbm_band, out.vbm_spin, out.cbm_spin);
    }
    return out;
}

DosResult Dos::compute(const PW& method, const cpu::Frame& frame) const {
    if (units::needs_conversion(frame, "electronic")) {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    if (n_bands < 2)
        throw std::invalid_argument("Dos::compute: n_bands must be >= 2");
    if (k_mesh < 1)
        throw std::invalid_argument("Dos::compute: k_mesh must be >= 1");
    if (!(sigma_ry > 0.0))
        throw std::invalid_argument("Dos::compute: sigma_ry must be > 0");
    if (n_bins < 2)
        throw std::invalid_argument("Dos::compute: n_bins must be >= 2");

    const bool use_smear = (method.smearing != ATV::electronic::Smearing::none);
    if (use_smear && !(method.degauss > 0.0))
        throw std::invalid_argument(
            "Dos::compute: degauss must be > 0 [Ry] when smearing is enabled");

    // The provider fixes the electron count before band-count admission.
    const int n_elec_est =
        internal::assign_nc_species(frame, method.potentials).n_elec;

    if (n_bands <= n_elec_est / 2)
        throw std::invalid_argument(
            "Dos::compute: need at least one empty state");
    if (method.spin_polarized && use_smear
        && n_bands < (n_elec_est + 1) / 2 + std::max(method.extra_bands, 0))
        throw std::invalid_argument(
            "Dos::compute: need ceil(n_e/2)+extra_bands for spin smearing");

    // The DOS mesh is another explicit k-list. Let Bands own SCF, the
    // frozen potential, residual checks and the integer-seed gap for both.
    const auto kg = internal::generate_mp_mesh(k_mesh, k_mesh, k_mesh);
    Bands bands;
    bands.n_bands = n_bands;
    bands.kfrac.reserve(kg.kpoints.size());
    for (const auto& k : kg.kpoints)
        bands.kfrac.push_back(vec_to_arr(k));
    const auto spectrum = bands.compute(method, frame);
    if (!use_smear
        && (spectrum.vbm_band < 0 || !std::isfinite(spectrum.e_vbm_ry)))
        throw std::invalid_argument("Dos::compute: missing occupied edge");
    DosResult out;
    out.scf_converged = spectrum.scf_converged;
    out.scf_energy_ry = spectrum.energy_ry;
    out.nspin = spectrum.nspin;
    out.magnetization = spectrum.magnetization;
    out.gap_ry = spectrum.gap_ry;
    out.e_vbm_ry = spectrum.e_vbm_ry;
    out.e_cbm_ry = spectrum.e_cbm_ry;

    std::vector<double> energies[2], weights;
    weights.reserve(kg.weights.size() * n_bands);
    for (const auto w : kg.weights)
        weights.insert(weights.end(), n_bands, w);
    double emin = e_min_ry;
    double emax = e_max_ry;
    for (int spin = 0; spin < out.nspin; ++spin) {
        auto& channel = energies[spin];
        channel.reserve(weights.size());
        const auto& rows =
            spin == 0 ? spectrum.eigenvalues_ry : spectrum.eigenvalues_beta_ry;
        for (const auto& row : rows)
            channel.insert(channel.end(), row.begin(), row.end());
        if (!(e_max_ry > e_min_ry)) {
            const auto [lo, hi] =
                std::minmax_element(channel.begin(), channel.end());
            emin = (spin ? std::min(emin, *lo) : *lo);
            emax = (spin ? std::max(emax, *hi) : *hi);
        }
    }
    if (!(e_max_ry > e_min_ry)) {
        emin -= 4 * sigma_ry;
        emax += 4 * sigma_ry;
    }
    const int degeneracy = 2 / out.nspin;
    gaussian_dos(energies[0], weights, emin, emax, n_bins, sigma_ry,
                 out.energy_ry, out.nspin == 1 ? out.dos : out.dos_alpha,
                 degeneracy);
    if (out.nspin == 2) {
        gaussian_dos(energies[1], weights, emin, emax, n_bins, sigma_ry,
                     out.energy_ry, out.dos_beta, degeneracy);
        out.dos.resize(out.dos_alpha.size());
        for (std::size_t i = 0; i < out.dos.size(); ++i)
            out.dos[i] = out.dos_alpha[i] + out.dos_beta[i];
    }
    double e_cut = out.e_vbm_ry;
    if (use_smear) {
        // One chemical potential across all spin channels on this mesh.
        std::vector<AccReal> all, w;
        all.reserve(out.nspin * weights.size());
        w.reserve(out.nspin * weights.size());
        for (int spin = 0; spin < out.nspin; ++spin) {
            all.insert(all.end(), energies[spin].begin(), energies[spin].end());
            w.insert(w.end(), weights.begin(), weights.end());
        }
        out.e_fermi_ry = electronic::find_fermi_level(
            all, w, AccReal(n_elec_est), AccReal(method.degauss),
            method.smearing, method.mp_order, AccReal(degeneracy));
        e_cut = out.e_fermi_ry;
    }
    out.n_elec_to_vbm = integrate_dos_to(out.energy_ry, out.dos, e_cut);
    return out;
}

} // namespace pw
} // namespace cpu
} // namespace ATV
