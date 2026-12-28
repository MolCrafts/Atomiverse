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
#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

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

    const auto ground = internal::solve_ground_state(frame, method);
    const auto& ions = ground.setup->ions;
    auto& ws = *ground.workspace;
    out.scf_converged = ground.scf.converged;
    out.energy_ry = ground.scf.energy;
    fill_ionic(out, frame, ions.ionic_charges);

    // Occupied bands per channel; a closed shell counts its one channel twice.
    const bool closed_shell = !method.spin_polarized;
    const auto n_occ =
        closed_shell
            ? std::array<int, 2>{ground.setup->n_bands, 0}
            : internal::collinear_occupations(ions.n_elec, method.multiplicity,
                                              "BerryPolarization::compute");

    for (int dir = 0; dir < 3; ++dir) {
        if (!directions[static_cast<std::size_t>(dir)])
            continue;
        std::vector<Vec3> kvec;
        for (const auto& f : string_kpoints(dir))
            kvec.push_back({static_cast<AccReal>(f[0]),
                            static_cast<AccReal>(f[1]),
                            static_cast<AccReal>(f[2])});
        const auto mesh =
            internal::make_pw_k_mesh(ions, frame.box, method.ecut_ry, kvec);

        double phase_sum = 0.0;
        for (std::size_t s = 0; s < ground.v_eff_r.size(); ++s) {
            ws.V_eff_r = ground.v_eff_r[s];
            phase_sum += string_phase_for_channel(mesh, ws, dir, k_string,
                                                  n_occ[s], residual, edges);
        }
        if (closed_shell)
            phase_sum *= 2;
        // The mean over the two spins, so that p_el = 2 phase / 2π always.
        out.phase_el[static_cast<std::size_t>(dir)] = 0.5 * phase_sum;
        out.p_el_frac[static_cast<std::size_t>(dir)] = phase_sum / two_pi;
        out.computed[static_cast<std::size_t>(dir)] = true;
    }
    assemble_totals(out, frame,
                    cpu::electronic::polarization_quantum(ions.ionic_charges,
                                                          closed_shell));
    return out;
}

} // namespace pw
} // namespace cpu
} // namespace ATV
