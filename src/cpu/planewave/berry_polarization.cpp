#include "atomiverse/cpu/units/frame.h"
/// @file cpu/planewave/berry_polarization.cpp
/// @brief King–Smith–Vanderbilt Berry-phase polarization on frozen PW
///        \(V_\mathrm{eff}\) (NSCF strings + occupied overlap determinants).
///        Closed-shell (f=2) and collinear-spin (f=1 per channel).

#include "atomiverse/cpu/planewave/berry_polarization.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/electronic/berry_phase.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/restricted_scf.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {

namespace {

// A common gap must separate occupied and empty states across all
// requested strings and both spin channels, even for fixed occupations.
struct BandEdges {
    AccReal valence = -std::numeric_limits<AccReal>::infinity();
    AccReal conduction = std::numeric_limits<AccReal>::infinity();
};

/// String-averaged Berry phase for one spin channel on frozen V_eff.
double string_phase_for_channel(const internal::PWKMesh& mesh,
                                internal::PWWorkspace& ws, int dir,
                                int k_string, int n_occ, AccReal residual,
                                BandEdges& edges) {
    std::vector<std::vector<std::complex<AccReal>>> coef(mesh.gv_k.size());
    internal::DavidsonSolver davidson(n_occ + 1, residual, 50);
    davidson.prepare(ws);
    const auto saved_point = ws.point();
    for (std::size_t ik = 0; ik < coef.size(); ++ik) {
        ws.bind(mesh.point(ik));

        if (ws.n_g <= n_occ)
            throw std::invalid_argument("BerryPolarization::compute: increase "
                                        "ecut_ry to resolve an empty band");
        davidson.step(ws);
        if (n_occ > 0)
            edges.valence = std::max(edges.valence, ws.eigenvalues[n_occ - 1]);
        edges.conduction = std::min(edges.conduction, ws.eigenvalues[n_occ]);
        if (edges.conduction - edges.valence <= 2 * residual)
            throw std::invalid_argument(
                "BerryPolarization::compute: an insulator requires a positive "
                "band gap resolved on the sampled strings");

        auto& c = coef[ik];
        c.resize(static_cast<std::size_t>(n_occ * ws.n_g));
        for (int b = 0; b < n_occ; ++b)
            for (int ig = 0; ig < ws.n_g; ++ig)
                c[static_cast<std::size_t>(b * ws.n_g + ig)] = ws.wfc(b, ig);
    }
    ws.bind(saved_point);

    if (n_occ == 0)
        return 0.0;

    std::vector<double> phases;
    for (std::size_t first = 0; first < coef.size(); first += k_string) {
        std::vector<std::complex<double>> dets;
        for (int j = 0; j < k_string; ++j) {
            const auto bra = first + j;
            const auto ket = first + (j + 1) % k_string;
            std::array<int, 3> shift{};
            shift[dir] = j == k_string - 1;
            dets.push_back(cpu::electronic::determinant(
                internal::occupied_overlap(mesh.gv_k[bra], coef[bra],
                                           mesh.gv_k[ket], coef[ket], n_occ,
                                           shift)));
        }
        phases.push_back(cpu::electronic::phase_from_link_dets(dets));
        ATV_DEBUG_CAT("pw", "berry dir={} n_occ={} string={} phi={:+.6f}", dir,
                      n_occ, first / k_string, phases.back());
    }
    return cpu::electronic::average_string_phase(phases);
}

void fill_ionic(BerryPolarizationResult& out, const cpu::Frame& frame,
                const std::vector<AccReal>& ionic_charges) {
    const auto recip = frame.box.recip_cell();
    const StorageReal* __restrict sx = frame.span(kAtom_x);
    const StorageReal* __restrict sy = frame.span(kAtom_y);
    const StorageReal* __restrict sz = frame.span(kAtom_z);
    const double two_pi = 2.0 * units::pi;
    for (int a = 0; a < frame.nlocal(); ++a) {
        const double zv = ionic_charges[a];
        for (int d = 0; d < 3; ++d) {
            double f = (static_cast<double>(recip(0, d)) * sx[a]
                        + static_cast<double>(recip(1, d)) * sy[a]
                        + static_cast<double>(recip(2, d)) * sz[a])
                       / two_pi;
            f -= std::floor(f);
            out.p_ion_frac[static_cast<std::size_t>(d)] += zv * f;
        }
    }
}

void assemble_totals(BerryPolarizationResult& out, const cpu::Frame& frame,
                     double quantum) {
    const auto& cell = frame.box.cell();
    for (int d = 0; d < 3; ++d) {
        if (!out.computed[static_cast<std::size_t>(d)])
            continue;
        out.p_frac[static_cast<std::size_t>(d)] =
            cpu::electronic::wrap_centered(
                out.p_ion_frac[static_cast<std::size_t>(d)]
                    + out.p_el_frac[static_cast<std::size_t>(d)],
                quantum);
        for (int c = 0; c < 3; ++c)
            out.dipole_e_ang[static_cast<std::size_t>(c)] +=
                out.p_frac[static_cast<std::size_t>(d)]
                * static_cast<double>(cell(c, d));
    }
}

} // namespace

std::vector<std::array<double, 3>>
BerryPolarization::string_kpoints(int dir) const {
    return cpu::electronic::string_kpoints(dir, k_perp, k_string);
}

BerryPolarizationResult
BerryPolarization::compute(const PW& method, const cpu::Frame& frame) const {
    if (units::needs_conversion(frame, "electronic")) {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    if (method.smearing != ATV::electronic::Smearing::none)
        throw std::invalid_argument(
            "BerryPolarization::compute: Berry-phase polarization requires "
            "an insulator (no metallic smearing)");
    if (k_perp < 1 || k_string < 2)
        throw std::invalid_argument(
            "BerryPolarization::compute: need k_perp >= 1 and k_string >= 2");

    const double two_pi = 2.0 * units::pi;
    BerryPolarizationResult out;
    const auto residual = internal::band_residual_target(method.tol);
    BandEdges edges;

    if (!method.spin_polarized) {
        // ── Closed-shell restricted path (spin factor f = 2) ───────────
        internal::PWSetup prob;
        internal::PWWorkspace ws;
        const PWResult scf =
            internal::run_restricted_scf(frame, method, prob, ws);
        const int n_occ = prob.n_bands;
        out.scf_converged = scf.converged;
        out.energy_ry = scf.energy;
        fill_ionic(out, frame, prob.ions.ionic_charges);

        for (int dir = 0; dir < 3; ++dir) {
            if (!directions[static_cast<std::size_t>(dir)])
                continue;
            const auto kf = string_kpoints(dir);
            std::vector<Vec3> kvec;
            kvec.reserve(kf.size());
            for (const auto& f : kf)
                kvec.push_back({static_cast<AccReal>(f[0]),
                                static_cast<AccReal>(f[1]),
                                static_cast<AccReal>(f[2])});
            const auto mesh = internal::make_pw_k_mesh(prob.ions, frame.box,
                                                       method.ecut_ry, kvec);
            const double phase = string_phase_for_channel(
                mesh, ws, dir, k_string, n_occ, residual, edges);
            out.phase_el[static_cast<std::size_t>(dir)] = phase;
            out.p_el_frac[static_cast<std::size_t>(dir)] = 2.0 * phase / two_pi;
            out.computed[static_cast<std::size_t>(dir)] = true;
        }
        assemble_totals(out, frame,
                        cpu::electronic::polarization_quantum(
                            prob.ions.ionic_charges, /*closed_shell=*/true));
        return out;
    }

    // ── Collinear spin path (spin factor f = 1 per channel) ────────────
    internal::PWSetup prob;
    internal::PWWorkspace ws;
    int n_alpha = 0;
    int n_beta = 0;
    const PWResult scf =
        internal::run_collinear_scf(frame, method, prob, ws, n_alpha, n_beta);
    out.scf_converged = scf.converged;
    out.energy_ry = scf.energy;
    fill_ionic(out, frame, prob.ions.ionic_charges);

    const int ng0 = prob.gv0.count();
    // Freeze V_eff(r) per spin for NSCF strings.
    internal::VeffBuilder veff;
    veff.prepare(ws);
    std::vector<AccReal> veff_r[2];
    for (int s = 0; s < 2; ++s) {
        for (int ig = 0; ig < ng0; ++ig)
            ws.V_xc_G[ig] = ws.V_xc_spin_G[static_cast<std::size_t>(s)][ig];
        veff.step(ws);
        veff_r[s].assign(ws.V_eff_r.begin(), ws.V_eff_r.begin() + ws.nr);
    }
    const int n_occ[2] = {n_alpha, n_beta};

    for (int dir = 0; dir < 3; ++dir) {
        if (!directions[static_cast<std::size_t>(dir)])
            continue;
        const auto kf = string_kpoints(dir);
        std::vector<Vec3> kvec;
        kvec.reserve(kf.size());
        for (const auto& f : kf)
            kvec.push_back({static_cast<AccReal>(f[0]),
                            static_cast<AccReal>(f[1]),
                            static_cast<AccReal>(f[2])});
        const auto mesh = internal::make_pw_k_mesh(prob.ions, frame.box,
                                                   method.ecut_ry, kvec);

        double phase_sum = 0.0;
        for (int s = 0; s < 2; ++s) {
            // Bind frozen H_σ.
            for (int i = 0; i < ws.nr; ++i)
                ws.V_eff_r[i] = veff_r[s][static_cast<std::size_t>(i)];
            const double phi_s = string_phase_for_channel(
                mesh, ws, dir, k_string, n_occ[s], residual, edges);
            phase_sum += phi_s;
            ATV_DEBUG_CAT("pw", "berry-spin dir={} spin={} phi={:+.6f}", dir, s,
                          phi_s);
        }
        // Mean phase so closed-shell identity p_el = 2*phase/2π holds when
        // N↑=N↓; total electronic polarization is always (φ↑+φ↓)/2π.
        out.phase_el[static_cast<std::size_t>(dir)] = 0.5 * phase_sum;
        out.p_el_frac[static_cast<std::size_t>(dir)] = phase_sum / two_pi;
        out.computed[static_cast<std::size_t>(dir)] = true;
    }
    // nspin=2 quantum is e (not 2e).
    assemble_totals(out, frame, /*quantum=*/1.0);
    return out;
}

} // namespace pw
} // namespace cpu
} // namespace ATV
