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
#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/internal/kpoint.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/electronic/smearing.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::pw
{

namespace
{

Vec3 arr_to_vec(const std::array<double, 3>& a)
{
    return {static_cast<AccReal>(a[0]), static_cast<AccReal>(a[1]), static_cast<AccReal>(a[2])};
}

std::array<double, 3> vec_to_arr(const Vec3& v)
{
    return {static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2])};
}

/// Diagonalize `n_bands` states at every k on the requested mesh (NSCF).
void nscf_evals_ry(const internal::PWKMesh& mesh, const internal::GroundState& ground, int n_bands, double dav_tol,
                   BandsResult& out)
{
    using namespace internal;
    const auto& frozen = *ground.workspace;
    const int n_kpts = static_cast<int>(mesh.kg.kpoints.size());
    std::vector<std::vector<double>>* const rows[] = {&out.eigenvalues_ry, &out.eigenvalues_beta_ry};
    for (std::size_t s = 0; s < ground.v_eff_r.size(); ++s)
        rows[s]->resize(n_kpts);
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
    const auto bytes = sizeof(std::complex<AccReal>) *
                       (20 * ng * wide + 4 * 64 * wide * wide + 8 * static_cast<std::size_t>(frozen.nr));
    const int affordable = static_cast<int>((1ULL << 30) / bytes);
    const int workers = std::max(1, std::min({n_kpts, device::max_team(), affordable}));
    std::vector<std::exception_ptr> failures(workers);
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1)
#endif
    for (int worker = 0; worker < workers; ++worker)
    {
        try
        {
            PWWorkspace ws;
            ws.fft_nx = frozen.fft_nx;
            ws.fft_ny = frozen.fft_ny;
            ws.fft_nz = frozen.fft_nz;
            ws.nr = frozen.nr;
            ws.omega = frozen.omega;
            ws.atom_pos_bohr = frozen.atom_pos_bohr;
            auto v_eff_r = ground.v_eff_r;
            ws.fft = std::make_unique<FFTPlan3D>(ws.fft_nx, ws.fft_ny, ws.fft_nz);
            // Empty states of a split spin manifold can require more expansions
            // than occupied SCF bands. Converged pairs still exit immediately.
            DavidsonSolver davidson(n_bands, final_band_solve_target(dav_tol), 100);
            FftBuffer<fftw_complex> work(static_cast<std::size_t>(ws.nr));
            std::vector<std::complex<AccReal>> hpsi;
            davidson.prepare(ws);

            const auto certified = [&] {
                for (int b = 0; b < n_bands; ++b)
                {
                    // A stalled Davidson expansion can return before reaching its
                    // target. Certify each Ritz pair before discarding the orbitals.
                    const auto* c = ws.wfc.data() + static_cast<std::size_t>(b) * ws.n_g;
                    pw_apply_h(ws, c, hpsi.data(), work.data());
                    AccReal residual2 = 0;
                    AccReal norm2 = 0;
                    for (int g = 0; g < ws.n_g; ++g)
                    {
                        residual2 += std::norm(hpsi[g] - ws.eigenvalues[b] * c[g]);
                        norm2 += std::norm(c[g]);
                    }
                    if (!(std::abs(norm2 - 1) <= 1e-8))
                        throw std::runtime_error("PW NSCF: unnormalized orbital");
                    if (!std::isfinite(residual2))
                        throw std::runtime_error("PW NSCF: nonfinite band residual");
                    if (!(residual2 <= dav_tol * dav_tol))
                        return false;
                }
                return true;
            };

            const auto solve = [&](std::vector<double>& row) {
                davidson.step(ws);
                if (!certified())
                {
                    // Restarts at a near-degenerate edge can repeatedly discard
                    // needed partners. Retain extra states on this k point only,
                    // without changing the frozen potential or returned spectrum.
                    if (ws.n_g == n_bands)
                        throw std::runtime_error("PW NSCF: unconverged band residual");
                    const int count = static_cast<int>(std::min<std::size_t>(wide, ws.n_g));
                    DavidsonSolver wider(count, final_band_solve_target(dav_tol), 100);
                    wider.prepare(ws);
                    wider.step(ws);
                    if (!certified())
                        throw std::runtime_error("PW NSCF: unconverged band residual");
                }

                row.resize(nb);
                for (int b = 0; b < n_bands; ++b)
                {
                    // Davidson eigenvalues are Hartree; report Ry.
                    const double e_ha = ws.eigenvalues[b];
                    row[static_cast<std::size_t>(b)] = e_ha / rounded_units::rydberg_to_hartree;
                }
            };

            for (int ik = worker; ik < n_kpts; ik += workers)
            {
                ws.bind(mesh.point(static_cast<std::size_t>(ik)));
                if (ws.n_g < n_bands)
                    throw std::invalid_argument("PW NSCF: fewer plane waves than requested bands");
                hpsi.resize(ws.n_g);

                // Equal sphere sizes do not imply equal bases at different k.
                ws.wfc.resize({static_cast<std::size_t>(0)});
                // Both spins share this k basis. Keep the alpha Ritz vectors
                // alongside Davidson's independent seeds for the beta solve.
                for (std::size_t s = 0; s < v_eff_r.size(); ++s)
                {
                    std::swap(ws.V_eff_r, v_eff_r[s]);
                    solve((*rows[s])[ik]);
                    std::swap(ws.V_eff_r, v_eff_r[s]);
                }
            }
        }
        catch (...)
        {
            failures[worker] = std::current_exception();
        }
    }
    for (const auto& failure : failures)
    {
        if (failure)
            std::rethrow_exception(failure);
    }
}

} // namespace

void Bands::set_n_bands(int count)
{
    if (count < 2)
        throw std::invalid_argument("Bands: n_bands must be >= 2 (got " + std::to_string(count) + ")");
    n_bands_ = count;
}

void Bands::set_path(std::vector<std::array<double, 3>> kfrac)
{
    if (kfrac.empty())
        throw std::invalid_argument("Bands: the path must have at least one k-point");
    kfrac_ = std::move(kfrac);
}

void Bands::set_diamond_path(int n_seg) { kfrac_ = cpu::electronic::fcc_band_path(n_seg); }

BandsResult Bands::compute(const PW& method, const cpu::Frame& frame) const
{
    internal::require_secondary_scf(method);
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    const bool use_smear = (method.smearing() != ATV::electronic::Smearing::none);

    BandsResult out;
    out.kfrac = kfrac_;

    std::vector<Vec3> kvec;
    kvec.reserve(out.kfrac.size());
    for (const auto& k : out.kfrac)
        kvec.push_back(arr_to_vec(k));

    const int n_elec = internal::assign_nc_species(frame, method.potentials()).n_elec;
    int n_alpha = std::max((n_elec + 1) / 2, 1);
    int n_beta = n_alpha;
    if (method.spin_polarized())
    {
        // Under smearing these counts only seed the SCF and define the gap.
        const auto occupied = internal::collinear_occupations(n_elec, method.multiplicity(), "Bands::compute");
        n_alpha = occupied[0];
        n_beta = occupied[1];
    }
    else if (!use_smear)
    {
        internal::require_closed_shell(n_elec, "Bands::compute");
    }
    if (n_bands_ < std::max(n_alpha, n_beta))
    {
        throw std::invalid_argument("Bands::compute: n_bands must be >= " + std::to_string(std::max(n_alpha, n_beta)) +
                                    ", the occupied bands of one spin channel");
    }

    const auto ground = internal::solve_ground_state(frame, method);
    if (method.spin_polarized())
    {
        out.nspin = 2;
        out.magnetization = ground.scf.magnetization;
    }
    out.scf_converged = ground.scf.converged;
    out.energy_ry = ground.scf.energy;
    if (use_smear)
        out.e_fermi_ry = ground.scf.e_fermi;
    const auto mesh = internal::make_pw_k_mesh(ground.setup->ions, frame.box, method.ecut_ry(), kvec);
    nscf_evals_ry(mesh, ground, n_bands_, internal::band_residual_target(method.tol()), out);

    // Integer-fill gap from the seed occupations, even under smearing.
    if (n_bands_ <= std::min(n_alpha, n_beta))
        return out;
    cpu::electronic::BandEdges edges;
    edges.scan(out.eigenvalues_ry, n_alpha);
    if (method.spin_polarized())
        edges.scan(out.eigenvalues_beta_ry, n_beta, 1);
    out.gap_ry = edges.gap();
    out.e_vbm_ry = edges.valence.energy;
    out.e_cbm_ry = edges.conduction.energy;
    out.vbm_k = edges.valence.k;
    out.cbm_k = edges.conduction.k;
    out.vbm_band = edges.valence.band;
    out.cbm_band = edges.conduction.band;
    out.vbm_spin = edges.valence.spin;
    out.cbm_spin = edges.conduction.spin;
    return out;
}

void Dos::set_k_mesh(int points)
{
    if (points < 1)
        throw std::invalid_argument("Dos: k_mesh must be >= 1 (got " + std::to_string(points) + ")");
    k_mesh_ = points;
}

void Dos::set_n_bands(int count)
{
    if (count < 2)
        throw std::invalid_argument("Dos: n_bands must be >= 2 (got " + std::to_string(count) + ")");
    n_bands_ = count;
}

void Dos::set_broadening(double sigma_ry)
{
    if (!(sigma_ry > 0) || !std::isfinite(sigma_ry))
        throw std::invalid_argument("Dos: sigma_ry must be finite and > 0 (got " + std::to_string(sigma_ry) + ")");
    sigma_ry_ = sigma_ry;
}

void Dos::set_energy_axis(int n_bins, std::optional<std::array<double, 2>> window_ry)
{
    if (n_bins < 2)
        throw std::invalid_argument("Dos: n_bins must be >= 2 (got " + std::to_string(n_bins) + ")");
    if (window_ry && !((*window_ry)[1] > (*window_ry)[0] && std::isfinite((*window_ry)[1] - (*window_ry)[0])))
        throw std::invalid_argument("Dos: window_ry must be finite and ascending");
    n_bins_ = n_bins;
    window_ry_ = window_ry;
}

DosResult Dos::compute(const PW& method, const cpu::Frame& frame) const
{
    internal::require_secondary_scf(method);
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    const bool use_smear = (method.smearing() != ATV::electronic::Smearing::none);

    // The provider fixes the electron count before band-count admission.
    const int n_elec_est = internal::assign_nc_species(frame, method.potentials()).n_elec;

    if (n_bands_ <= n_elec_est / 2)
        throw std::invalid_argument("Dos::compute: need at least one empty state");
    if (method.spin_polarized() && use_smear && n_bands_ < (n_elec_est + 1) / 2 + method.extra_bands())
        throw std::invalid_argument("Dos::compute: need ceil(n_e/2)+extra_bands for spin smearing");

    // The DOS mesh is another explicit k-list. Let Bands own SCF, the
    // frozen potential, residual checks and the integer-seed gap for both.
    const auto kg = internal::generate_mp_mesh(k_mesh_, k_mesh_, k_mesh_);
    Bands bands;
    bands.set_n_bands(n_bands_);
    std::vector<std::array<double, 3>> kfrac;
    kfrac.reserve(kg.kpoints.size());
    for (const auto& k : kg.kpoints)
        kfrac.push_back(vec_to_arr(k));
    bands.set_path(std::move(kfrac));
    const auto spectrum = bands.compute(method, frame);
    if (!use_smear && (spectrum.vbm_band < 0 || !std::isfinite(spectrum.e_vbm_ry)))
        throw std::invalid_argument("Dos::compute: missing occupied edge");
    DosResult out;
    out.scf_converged = spectrum.scf_converged;
    out.scf_energy_ry = spectrum.energy_ry;
    out.nspin = spectrum.nspin;
    out.magnetization = spectrum.magnetization;
    out.gap_ry = spectrum.gap_ry;
    out.e_vbm_ry = spectrum.e_vbm_ry;
    out.e_cbm_ry = spectrum.e_cbm_ry;

    std::vector<double> energies[2];
    std::vector<double> weights;
    weights.reserve(kg.weights.size() * n_bands_);
    for (const auto w : kg.weights)
        weights.insert(weights.end(), n_bands_, w);
    double emin = window_ry_ ? (*window_ry_)[0] : 0;
    double emax = window_ry_ ? (*window_ry_)[1] : 0;
    for (int spin = 0; spin < out.nspin; ++spin)
    {
        auto& channel = energies[spin];
        channel.reserve(weights.size());
        const auto& rows = spin == 0 ? spectrum.eigenvalues_ry : spectrum.eigenvalues_beta_ry;
        for (const auto& row : rows)
            channel.insert(channel.end(), row.begin(), row.end());
        if (!window_ry_)
        {
            const auto [lo, hi] = std::ranges::minmax_element(channel);
            emin = (spin ? std::min(emin, *lo) : *lo);
            emax = (spin ? std::max(emax, *hi) : *hi);
        }
    }
    if (!window_ry_)
    {
        emin -= 4 * sigma_ry_;
        emax += 4 * sigma_ry_;
    }
    const int degeneracy = 2 / out.nspin;
    cpu::electronic::gaussian_dos(energies[0], weights, emin, emax, n_bins_, sigma_ry_, out.energy_ry,
                                  out.nspin == 1 ? out.dos : out.dos_alpha, degeneracy);
    if (out.nspin == 2)
    {
        cpu::electronic::gaussian_dos(energies[1], weights, emin, emax, n_bins_, sigma_ry_, out.energy_ry, out.dos_beta,
                                      degeneracy);
        out.dos.resize(out.dos_alpha.size());
        for (std::size_t i = 0; i < out.dos.size(); ++i)
            out.dos[i] = out.dos_alpha[i] + out.dos_beta[i];
    }
    double e_cut = out.e_vbm_ry;
    if (use_smear)
    {
        // One chemical potential across all spin channels on this mesh.
        std::vector<AccReal> all;
        std::vector<AccReal> w;
        all.reserve(out.nspin * weights.size());
        w.reserve(out.nspin * weights.size());
        for (int spin = 0; spin < out.nspin; ++spin)
        {
            all.insert(all.end(), energies[spin].begin(), energies[spin].end());
            w.insert(w.end(), weights.begin(), weights.end());
        }
        out.e_fermi_ry = ATV::electronic::find_fermi_level(all, w, static_cast<AccReal>(n_elec_est),
                                                           static_cast<AccReal>(method.degauss()), method.smearing(),
                                                           method.mp_order(), static_cast<AccReal>(degeneracy));
        e_cut = out.e_fermi_ry;
    }
    out.n_elec_to_vbm = cpu::electronic::integrate_dos_to(out.energy_ry, out.dos, e_cut);
    return out;
}

} // namespace ATV::cpu::pw
