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
#include "atomiverse/cpu/planewave/internal/veff_builder.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::pw
{

namespace
{

// A common gap must separate occupied and empty states across all
// requested strings and both spin channels, even for fixed occupations.
struct BandEdges
{
    AccReal valence = -std::numeric_limits<AccReal>::infinity();
    AccReal conduction = std::numeric_limits<AccReal>::infinity();
};

/// String-averaged Berry phase for one spin channel on frozen V_eff.
double string_phase_for_channel(const internal::PWKMesh& mesh, internal::PWWorkspace& ws, int dir, int k_string,
                                int n_occ, AccReal residual, BandEdges& edges)
{
    using Coefficient = std::complex<AccReal>;
    const auto& spheres = mesh.gv_k;
    const auto largest = std::ranges::max_element(spheres, {}, &internal::GVectorList::count);
    const auto capacity = static_cast<std::size_t>(n_occ) * largest->count();
    std::vector<Coefficient> first, previous;
    first.reserve(capacity);
    if (k_string > 2)
        previous.reserve(capacity);

    // Keep just one determinant per link until the gap has been checked
    // throughout the channel. A later gap failure takes precedence over a
    // vanishing overlap, even on a different string.
    std::vector<std::complex<double>> dets(spheres.size());
    internal::DavidsonSolver davidson(n_occ + 1, residual, 50);
    davidson.prepare(ws, &mesh);
    const auto saved_point = ws.point();
    std::array<int, 3> closure{};
    closure[dir] = 1;
    for (std::size_t start = 0; start < spheres.size(); start += k_string)
    {
        for (int j = 0; j < k_string; ++j)
        {
            const auto ik = start + j;
            ws.bind(mesh.point(ik));
            if (ws.n_g <= n_occ)
            {
                throw std::invalid_argument("BerryPolarization::compute: increase "
                                            "ecut_ry to resolve an empty band");
            }
            davidson.step(ws);
            if (n_occ > 0)
                edges.valence = std::max(edges.valence, ws.eigenvalues[n_occ - 1]);
            edges.conduction = std::min(edges.conduction, ws.eigenvalues[n_occ]);
            if (edges.conduction - edges.valence <= 2 * residual)
            {
                throw std::invalid_argument("BerryPolarization::compute: an insulator requires a positive "
                                            "band gap resolved on the sampled strings");
            }
            if (n_occ == 0)
                continue;

            // Davidson overwrites the band-major block at its next step.
            // Borrow only occupied rows and retire each bra after its link.
            const std::span<const Coefficient> current(ws.wfc.data(), static_cast<std::size_t>(n_occ) * ws.n_g);
            if (j == 0)
            {
                first.assign(current.begin(), current.end());
                continue;
            }
            const auto& bra = j == 1 ? first : previous;
            dets[ik - 1] = cpu::electronic::determinant(
                internal::occupied_overlap(spheres[ik - 1], bra, spheres[ik], current, n_occ, {}));
            if (j + 1 < k_string)
                previous.assign(current.begin(), current.end());
            else
                // u(k0 + b_dir) uses the first block at G + b_dir.
                dets[ik] = cpu::electronic::determinant(
                    internal::occupied_overlap(spheres[ik], current, spheres[start], first, n_occ, closure));
        }
    }
    ws.bind(saved_point);

    if (n_occ == 0)
        return 0.0;
    std::vector<double> phases;
    phases.reserve(spheres.size() / k_string);
    for (std::size_t start = 0; start < spheres.size(); start += k_string)
    {
        phases.push_back(cpu::electronic::phase_from_link_dets(std::span(dets).subspan(start, k_string)));
        ATV_DEBUG_CAT("pw", "berry dir={} n_occ={} string={} phi={:+.6f}", dir, n_occ, start / k_string, phases.back());
    }
    return cpu::electronic::average_string_phase(phases);
}

void fill_ionic(BerryPolarizationResult& out, const cpu::Frame& frame, const std::vector<AccReal>& ionic_charges)
{
    const auto recip = frame.box.recip_cell();
    const StorageReal* __restrict sx = frame.span(kAtom_x);
    const StorageReal* __restrict sy = frame.span(kAtom_y);
    const StorageReal* __restrict sz = frame.span(kAtom_z);
    const double two_pi = 2.0 * units::pi;
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const double zv = ionic_charges[a];
        for (int d = 0; d < 3; ++d)
        {
            double f = (static_cast<double>(recip(0, d)) * sx[a] + static_cast<double>(recip(1, d)) * sy[a] +
                        static_cast<double>(recip(2, d)) * sz[a]) /
                       two_pi;
            f -= std::floor(f);
            out.p_ion_frac[static_cast<std::size_t>(d)] += zv * f;
        }
    }
}

void assemble_totals(BerryPolarizationResult& out, const cpu::Frame& frame, double quantum)
{
    const auto& cell = frame.box.cell();
    for (int d = 0; d < 3; ++d)
    {
        if (!out.computed[static_cast<std::size_t>(d)])
            continue;
        out.p_frac[static_cast<std::size_t>(d)] = cpu::electronic::wrap_centered(
            out.p_ion_frac[static_cast<std::size_t>(d)] + out.p_el_frac[static_cast<std::size_t>(d)], quantum);
        for (int c = 0; c < 3; ++c)
        {
            out.dipole_e_ang[static_cast<std::size_t>(c)] +=
                out.p_frac[static_cast<std::size_t>(d)] * static_cast<double>(cell(c, d));
        }
    }
}

} // namespace

void BerryPolarization::set_strings(int k_perp, int k_string)
{
    if (k_perp < 1)
        throw std::invalid_argument("BerryPolarization: k_perp must be >= 1 (got " + std::to_string(k_perp) + ")");
    if (k_string < 2)
        throw std::invalid_argument("BerryPolarization: k_string must be >= 2 (got " + std::to_string(k_string) + ")");
    k_perp_ = k_perp;
    k_string_ = k_string;
}

std::vector<std::array<double, 3>> BerryPolarization::string_kpoints(int dir) const
{
    return cpu::electronic::string_kpoints(dir, k_perp_, k_string_);
}

BerryPolarizationResult BerryPolarization::compute(const PW& method, const cpu::Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto native = units::convert(frame, "electronic");
        return compute(method, native);
    }
    if (method.smearing() != ATV::electronic::Smearing::none)
    {
        throw std::invalid_argument("BerryPolarization::compute: Berry-phase polarization requires "
                                    "an insulator (no metallic smearing)");
    }

    const double two_pi = 2.0 * units::pi;
    BerryPolarizationResult out;
    const auto residual = internal::band_residual_target(method.tol());
    BandEdges edges;

    const auto ground = internal::solve_ground_state(frame, method);
    const auto& ions = ground.setup->ions;
    auto& ws = *ground.workspace;
    out.scf_converged = ground.scf.converged;
    out.energy_ry = ground.scf.energy;
    fill_ionic(out, frame, ions.ionic_charges);

    // Occupied bands per channel; a closed shell counts its one channel twice.
    const bool closed_shell = !method.spin_polarized();
    const auto n_occ = closed_shell ? std::array<int, 2>{ground.setup->n_bands, 0}
                                    : internal::collinear_occupations(ions.n_elec, method.multiplicity(),
                                                                      "BerryPolarization::compute");

    for (int dir = 0; dir < 3; ++dir)
    {
        if (!directions_[static_cast<std::size_t>(dir)])
            continue;
        std::vector<Vec3> kvec;
        for (const auto& f : string_kpoints(dir))
            kvec.emplace_back(static_cast<AccReal>(f[0]), static_cast<AccReal>(f[1]), static_cast<AccReal>(f[2]));
        const auto mesh = internal::make_pw_k_mesh(ions, frame.box, method.ecut_ry(), kvec);

        // Transform the frozen potential on the smallest supported grid
        // resolving the density modes and every intra-sphere G - G'.
        internal::PWWorkspace compact;
        auto& bands = internal::prepare_band_workspace(ws, compact, mesh.gv_k);
        internal::VeffBuilder veff;
        if (compact.fft)
            veff.prepare(bands);
        double phase_sum = 0.0;
        for (std::size_t s = 0; s < ground.v_eff_r.size(); ++s)
        {
            if (compact.fft)
            {
                if (!closed_shell)
                    ws.V_xc_G = ws.V_xc_spin_G[s];
                veff.step(ws, &bands);
            }
            else
                bands.V_eff_r = ground.v_eff_r[s];
            phase_sum += string_phase_for_channel(mesh, bands, dir, k_string_, n_occ[s], residual, edges);
        }
        if (closed_shell)
            phase_sum *= 2;
        // The mean over the two spins, so that p_el = 2 phase / 2π always.
        out.phase_el[static_cast<std::size_t>(dir)] = 0.5 * phase_sum;
        out.p_el_frac[static_cast<std::size_t>(dir)] = phase_sum / two_pi;
        out.computed[static_cast<std::size_t>(dir)] = true;
    }
    assemble_totals(out, frame, cpu::electronic::polarization_quantum(ions.ionic_charges, closed_shell));
    return out;
}

} // namespace ATV::cpu::pw
