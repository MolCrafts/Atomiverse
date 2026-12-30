/// @file cpu/planewave/internal/pw_setup.cpp
/// @brief Host-side plane-wave SCF problem assembly shared by both backends.

#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/pulay_coefficients.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/paw_one_center.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/electronic/norm_conserving_potential.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace ATV::cpu::pw::internal
{

namespace
{

/// True when this process should emit console logs — MPI rank 0, or any
/// run where MPI is not built/initialized. Mirrors the explicit rank
/// gate `PW::calc_energy()` applies around its ATV_INFO/ATV_DEBUG calls.
bool log_rank0()
{
#ifdef ATV_HAS_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
    {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank == 0;
    }
#endif
    return true;
}

std::complex<AccReal> structure_factor(const Vec3& g, const std::vector<Vec3>& positions)
{
    AccReal re = 0;
    AccReal im = 0;
    for (const auto& pos : positions)
    {
        const AccReal phase = g[0] * pos[0] + g[1] * pos[1] + g[2] * pos[2];
        re += std::cos(phase);
        im -= std::sin(phase);
    }
    return {re, im};
}

std::vector<Vec3> pos_to_bohr(const cpu::Frame& frame)
{
    auto a2b = static_cast<AccReal>(units::kAngstromInBohr);
    std::vector<Vec3> pos;
    const StorageReal* __restrict sp_x = frame.span(kAtom_x);
    const StorageReal* __restrict sp_y = frame.span(kAtom_y);
    const StorageReal* __restrict sp_z = frame.span(kAtom_z);
    pos.reserve(frame.nlocal());
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        pos.emplace_back(static_cast<AccReal>(sp_x[i]) * a2b, static_cast<AccReal>(sp_y[i]) * a2b,
                         static_cast<AccReal>(sp_z[i]) * a2b);
    }
    return pos;
}

/// Spherical Bessel j_l(x) = x^l b_l(x) for l ≤ 3 (regularized_bessel_jet
/// throws for any other l: no silent fallback).
AccReal spherical_bessel(int l, AccReal x) { return std::pow(x, l) * regularized_bessel_jet(l, x).value; }

} // namespace

namespace
{
// D is a real symmetric matrix in Ha. Distinct angular momenta cannot
// couple in this spherical KB representation; never silently discard an
// incomplete or unsupported matrix.
void validate_coupling(const internal::NcPotentialData& upf)
{
    const int n_proj = upf.n_proj();
    if (upf.d_ij.size() != static_cast<std::size_t>(n_proj) * n_proj)
        throw std::invalid_argument("KB projectors: D_ij shape mismatch");
    for (int i = 0; i < n_proj; ++i)
    {
        for (int j = 0; j < n_proj; ++j)
        {
            const auto value = upf.d_ij[static_cast<std::size_t>(i) * n_proj + j];
            if (!std::isfinite(value) || value != upf.d_ij[static_cast<std::size_t>(j) * n_proj + i])
                throw std::invalid_argument("KB projectors: D_ij must be finite and symmetric");
            if (upf.kb[i].l != upf.kb[j].l && value != static_cast<AccReal>(0))
                throw std::invalid_argument("KB projectors: D_ij couples different angular momenta");
        }
    }
}
void rotate_nc_channels(const NcPotentialData& upf, int ng, const std::vector<int>& proj_l,
                        const std::vector<std::vector<AccReal>>& fl_all, std::vector<int>& rotated_l,
                        std::vector<AccReal>& eff_D, std::vector<std::vector<AccReal>>& fl_trans)
{
    const int n_proj = upf.n_proj();
    std::map<int, std::vector<int>> angular_blocks;
    for (int ip = 0; ip < n_proj; ++ip)
        angular_blocks[proj_l[ip]].push_back(ip);
    int ip_out = 0;
    for (const auto& [l, indices] : angular_blocks)
    {
        const int nl = static_cast<int>(indices.size());
        linalg::RealMatrix block = xt::zeros<double>({nl, nl});
        for (int i = 0; i < nl; ++i)
        {
            for (int j = 0; j < nl; ++j)
                block(i, j) = upf.d_ij[static_cast<std::size_t>(indices[i]) * n_proj + indices[j]];
        }
        // Canonical LAPACK eigensolve: columns U(:,k), D = U diag(lambda) U^T.
        // Handles every block size, including already-diagonal permutations.
        const auto [eigenvalues, eigenvectors] = xt::linalg::eigh(block);
        for (int k = 0; k < nl; ++k, ++ip_out)
        {
            fl_trans[ip_out].assign(ng, static_cast<AccReal>(0));
            for (int i = 0; i < nl; ++i)
            {
                for (int ig = 0; ig < ng; ++ig)
                    fl_trans[ip_out][ig] += eigenvectors(i, k) * fl_all[indices[i]][ig];
            }
            eff_D[ip_out] = eigenvalues(k);
            rotated_l[ip_out] = l;
        }
    }
}
} // namespace

/// Build Kleinman-Bylander non-local projectors in G-space for one
/// k-sphere. The radial table is evaluated at q = |k+G| — the projector
/// of a Bloch state lives on k+G, so the table is k-dependent and must
/// be rebuilt per k-point (size gv.count(), which also differs per k).
void setup_kb_projectors(KBProjectors& out, const internal::GVectorList& gv, const internal::NcPotentialData& upf,
                         const std::vector<Vec3>& pos_bohr, AccReal omega)
{
    if (!(omega > static_cast<AccReal>(0)) || !std::isfinite(omega))
        throw std::invalid_argument("KB projectors: cell volume must be finite and positive");
    int n_atoms = static_cast<int>(pos_bohr.size());
    int ng = gv.count();
    out.assign(n_atoms, {});
    if (upf.bare_coulomb)
    {
        upf.validate();
        return;
    }

    // Precompute f_l(q) for each projector (radial integral, same for all atoms)
    int n_proj = upf.n_proj();
    upf.validate_radial_mesh();
    for (const auto& projector : upf.kb)
    {
        if (projector.radial_points < 3 || projector.radial_points > projector.beta.size() ||
            projector.beta.size() > upf.r.size())
        {
            throw std::invalid_argument("KB projectors: declare a valid radial "
                                        "integration domain within PP_R");
        }
    }
    std::vector<std::vector<AccReal>> fl_all(n_proj);
    std::vector<int> proj_l(n_proj);
    for (size_t ip = 0; ip < upf.kb.size(); ++ip)
    {
        const auto& kb = upf.kb[ip];
        proj_l[ip] = kb.l;
        fl_all[ip].resize(ng, static_cast<AccReal>(0));
        // Tabulate R_l=f_l/q^l, as the force/stress jets do, and restore q^l
        // analytically: both paths then share every interpolated value.
        RadialTable radial([&](AccReal radius) {
            const auto reduced = nc_projector_reduced_value(upf, ip, radius);
            return upf.paw ? std::pow(radius, kb.l) * reduced : reduced;
        });
        for (int ig = 0; ig < ng; ++ig)
        {
            const AccReal q = (gv.g[ig] + gv.kvec).norm();
            fl_all[ip][ig] = upf.paw ? radial(q) : std::pow(q, kb.l) * radial(q);
        }
    }

    validate_coupling(upf);
    std::vector<AccReal> eff_D(n_proj);
    std::vector<int> rotated_l(n_proj);
    std::vector<std::vector<AccReal>> fl_trans(n_proj);
    std::optional<PawHarmonics> paw;
    // PAW occupations and radial products are in the original projector basis.
    if (upf.paw)
    {
        paw.emplace(upf.l_max);
        rotated_l = std::move(proj_l);
        fl_trans = std::move(fl_all);
    }
    else
    {
        rotate_nc_channels(upf, ng, proj_l, fl_all, rotated_l, eff_D, fl_trans);
    }
    auto ng_sz = static_cast<std::size_t>(ng);
    for (int ia = 0; ia < n_atoms; ++ia)
    {
        out[ia].resize(n_proj);
        for (int ip = 0; ip < n_proj; ++ip)
        {
            out[ia][ip].l = rotated_l[ip];
            out[ia][ip].d = eff_D[ip];
            out[ia][ip].f_G.resize({ng_sz});
            const int l = rotated_l[ip];
            const int nm = n_m_for_l(l);
            auto& beta = out[ia][ip].beta_G;
            beta = xt::zeros<std::complex<AccReal>>({static_cast<std::size_t>(nm), ng_sz});
            const AccReal pref = static_cast<AccReal>(4.0 * M_PI) / std::sqrt(omega);
            const auto phase_l = minus_i_power(l);
            const std::complex<AccReal> im_l(phase_l.re, phase_l.im);
            std::array<AccReal, kMaxProjectorComponents> ylm{};
            for (int ig = 0; ig < ng; ++ig)
            {
                const AccReal fl = fl_trans[ip][ig];
                out[ia][ip].f_G[ig] = fl;
                if (fl == static_cast<AccReal>(0))
                    continue;
                const Vec3 q = gv.g[ig] + gv.kvec;
                const AccReal phase = q[0] * pos_bohr[ia][0] + q[1] * pos_bohr[ia][1] + q[2] * pos_bohr[ia][2];
                const double length = q.norm();
                if (paw)
                {
                    const double inv = length > 0 ? 1 / length : 0;
                    for (int m = 0; m < nm; ++m)
                        ylm[m] = (*paw)(l * l + m, q[0] * inv, q[1] * inv, q[2] * inv);
                }
                else
                {
                    compute_ylm(q[0], q[1], q[2], length, l, ylm.data());
                }
                const std::complex<AccReal> atomic_phase(std::cos(phase), -std::sin(phase));
                for (int m = 0; m < nm; ++m)
                    beta(m, ig) = pref * im_l * ylm[m] * fl * atomic_phase;
            }
        }
    }
}

std::vector<AccReal> atomic_radial_transform(const GVectorList& gv, const NcPotentialData& upf, int iw, AccReal omega,
                                             std::size_t points)
{
    if (points > upf.r.size())
        throw std::invalid_argument("Atomic radial transform exceeds the radial mesh");
    const int ng = gv.count();
    const AccReal pref = static_cast<AccReal>(4.0 * M_PI) / std::sqrt(omega);
    int l = upf.lchi[iw];
    regularized_bessel_jet(l, 0); // reject l > 3 before tabulating
    const auto& r = upf.r;
    const auto& chi_r = upf.chi[iw];
    if (chi_r.size() != r.size())
        throw std::invalid_argument("Atomic wavefunction must match PP_R");
    std::vector<AccReal> integrand(points);

    std::vector<AccReal> values(ng);
    RadialTable orbital([&](AccReal radius) {
        for (std::size_t ir = 0; ir < points; ++ir)
            integrand[ir] = chi_r[ir] * spherical_bessel(l, radius * r[ir]) * r[ir];
        return upf.integrate_radial(integrand) * pref;
    });
    for (int ig = 0; ig < ng; ++ig)
        values[ig] = orbital((gv.g[ig] + gv.kvec).norm());
    return values;
}

namespace
{

/// Build atomic wavefunctions in G-space for the initial guess on one
/// k-sphere; the radial transform is evaluated at q = |k+G| (chi_G = (4π/√Ω) ∫
/// χ(r)·j_l(qr)·r dr).
void setup_atomic_wfc(AtomicOrbitals& out, const internal::GVectorList& gv, const internal::NcPotentialData& upf,
                      int n_atoms, AccReal omega)
{
    int ng = gv.count();

    std::vector<std::vector<AccReal>> chi_g_all(upf.nwfc);
    for (int iw = 0; iw < upf.nwfc; ++iw)
        chi_g_all[iw] = atomic_radial_transform(gv, upf, iw, omega, upf.r.size());

    // Store for each atom (radial part shared; structure factor applied later)
    out.assign(n_atoms, {});
    auto ng_sz = static_cast<std::size_t>(ng);
    for (int ia = 0; ia < n_atoms; ++ia)
    {
        out[ia].resize(upf.nwfc);
        for (int iw = 0; iw < upf.nwfc; ++iw)
        {
            out[ia][iw].l = upf.lchi[iw];
            out[ia][iw].chi_G.resize({ng_sz});
            for (int ig = 0; ig < ng; ++ig)
                out[ia][iw].chi_G[ig] = chi_g_all[iw][ig];
        }
    }
}

} // namespace

/// Radial → G-space transform of the local pseudopotential: V_loc (r) → −Z/r at
/// large r, so the bare integrand r²·V·j0(Gr) does not decay and the quadrature
/// diverges. Add and subtract an erf-screened Coulomb: the difference V +
/// Z·erf(r)/r decays like erfc, and the screened Coulomb has the analytic
/// transform −(4πZ/ΩG²)·exp(−G²/4).
///
/// The G=0 element gets the finite part only (the "αZ" term): V(0) = (4π/Ω)∫
/// r²(V(r) + Z/r) dr — the divergent jellium piece is cancelled against the
/// Ewald/Hartree G=0 conventions exactly as for the local potential. All
/// outputs in Hartree.
std::vector<AccReal> nc_vloc_to_gspace(const internal::NcPotentialData& upf, const internal::GVectorList& gv,
                                       AccReal omega)
{
    std::vector<AccReal> vg(gv.count(), static_cast<AccReal>(0));
    LocalFourierTable local(upf, omega, false);
    for (int ig = 0; ig < gv.count(); ++ig)
        vg[ig] = local(gv.g[ig].norm()).value;
    return vg;
}

void require_closed_shell(int n_elec, const char* where)
{
    if (n_elec % 2 == 0)
        return;
    throw std::invalid_argument(std::string(where) + ": " + std::to_string(n_elec) +
                                " valence electrons is not closed-shell — use set_spin(true) "
                                "for open shell, or set_smearing for metallic occupations");
}

std::array<int, 2> collinear_occupations(int n_elec, std::optional<int> requested, const char* where)
{
    const int multiplicity = requested.value_or(1 + n_elec % 2);
    if (multiplicity < 1)
        throw std::invalid_argument(std::string(where) + ": multiplicity must be >= 1 when spin_polarized");
    const int unpaired = multiplicity - 1;
    if (unpaired > n_elec || (n_elec + unpaired) % 2 != 0)
    {
        throw std::invalid_argument(std::string(where) + ": n_elec and multiplicity have incompatible parity (" +
                                    std::to_string(n_elec) + " valence electrons, multiplicity " +
                                    std::to_string(multiplicity) + ")");
    }
    return {(n_elec + unpaired) / 2, (n_elec - unpaired) / 2};
}

std::vector<std::vector<AccReal>> nc_vloc_to_gspace(std::span<const std::shared_ptr<const NcPotentialData>> species,
                                                    const GVectorList& gv, AccReal omega)
{
    std::vector<std::vector<AccReal>> form_factors;
    form_factors.reserve(species.size());
    for (const auto& nc : species)
        form_factors.push_back(nc_vloc_to_gspace(*nc, gv, omega));
    return form_factors;
}

namespace
{
void setup_species_k_tables(PWKMesh& out, const PWIons& ions)
{
    const auto n_atoms = ions.atom_species.size();
    const auto n_k = out.gv_k.size();
    out.kb_proj_k.assign(n_k, {});
    out.atom_wfc_k.assign(n_k, {});
    for (std::size_t ik = 0; ik < n_k; ++ik)
    {
        out.kb_proj_k[ik].resize(n_atoms);
        out.atom_wfc_k[ik].resize(n_atoms);
    }
    for (std::size_t kind = 0; kind < ions.species.size(); ++kind)
    {
        const auto& nc = *ions.species[kind];
        // Validated point ions have neither projectors nor orbitals. The
        // empty per-atom slots above already represent them at every k.
        if (nc.bare_coulomb)
            continue;
        std::vector<std::size_t> atoms;
        std::vector<Vec3> positions;
        for (std::size_t ia = 0; ia < n_atoms; ++ia)
        {
            if (ions.atom_species[ia] != kind)
                continue;
            atoms.push_back(ia);
            positions.push_back(ions.positions[ia]);
        }
        if (atoms.empty())
            continue;
        for (std::size_t ik = 0; ik < n_k; ++ik)
        {
            KBProjectors projectors;
            setup_kb_projectors(projectors, out.gv_k[ik], nc, positions, ions.vol_bohr);
            for (std::size_t j = 0; j < atoms.size(); ++j)
                out.kb_proj_k[ik][atoms[j]] = std::move(projectors[j]);
            if (nc.nwfc > 0)
            {
                AtomicOrbitals orbitals;
                setup_atomic_wfc(orbitals, out.gv_k[ik], nc, static_cast<int>(atoms.size()), ions.vol_bohr);
                for (std::size_t j = 0; j < atoms.size(); ++j)
                    out.atom_wfc_k[ik][atoms[j]] = std::move(orbitals[j]);
            }
        }
    }
}

// Keep integer mode labels and the quadrature geometry fixed while changing
// their metric. Sorting or re-enumerating at the strained cutoff would give a
// discontinuous band space rather than the derivative of the reference basis.
GVectorList strained_g_vectors(const GVectorList& reference, const cpu::Box& box_bohr, const Vec3& kcart)
{
    GVectorList out = reference;
    out.kvec = kcart;
    const auto recip = box_bohr.recip_cell();
    for (int ig = 0; ig < out.count(); ++ig)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            out.g[ig][axis] = recip(axis, 0) * static_cast<AccReal>(out.h[ig]) +
                              recip(axis, 1) * static_cast<AccReal>(out.k[ig]) +
                              recip(axis, 2) * static_cast<AccReal>(out.l[ig]);
        }
        const Vec3 q = out.g[ig] + kcart;
        out.ekin[ig] = static_cast<AccReal>(.5) * q.norm_squared();
    }
    return out;
}

PWKMesh assemble_k_mesh(const PWIons& ions, const cpu::Box& box_bohr, AccReal ecut_ht, KPointGrid grid,
                        std::span<const GVectorList> reference)
{
    PWKMesh mesh;
    mesh.kg = std::move(grid);
    mesh.gv_k.reserve(mesh.kg.kpoints.size());
    const auto recip = box_bohr.recip_cell();
    for (std::size_t ik = 0; ik < mesh.kg.kpoints.size(); ++ik)
    {
        const auto& kf = mesh.kg.kpoints[ik];
        const Vec3 kc{recip(0, 0) * kf[0] + recip(0, 1) * kf[1] + recip(0, 2) * kf[2],
                      recip(1, 0) * kf[0] + recip(1, 1) * kf[1] + recip(1, 2) * kf[2],
                      recip(2, 0) * kf[0] + recip(2, 1) * kf[1] + recip(2, 2) * kf[2]};
        mesh.gv_k.push_back(!reference.empty() ? strained_g_vectors(reference[ik], box_bohr, kc)
                                               : enumerate_g_vectors(box_bohr, ecut_ht, kc));
    }
    setup_species_k_tables(mesh, ions);
    return mesh;
}

void set_density_grid(GVectorList& gv0, const std::array<int, 3>& fft_grid, bool paw)
{
    if (fft_grid != std::array<int, 3>{})
    {
        std::array minimum{gv0.nx, gv0.ny, gv0.nz};
        if (paw)
        {
            // For an explicit PAW density mesh only the retained G indices
            // need to lie strictly below Nyquist. The automatic mesh has an extra guard cell.
            const std::array indices{&gv0.h, &gv0.k, &gv0.l};
            for (int a = 0; a < 3; ++a)
            {
                minimum[a] = 2;
                for (int g : *indices[a])
                    minimum[a] = std::max(minimum[a], 2 * (1 + std::abs(g)));
            }
        }
        int points = 1;
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto extent = fft_grid[axis];
            if (extent < minimum[axis] || extent % 2 != 0 || extent > std::numeric_limits<int>::max() / points)
            {
                if (paw)
                {
                    throw std::invalid_argument("PAW fft_grid requires even dimensions of at least 2(1 + max |h|) "
                                                "per axis for retained density indices h and a representable size");
                }
                throw std::invalid_argument("PW fft_grid requires even dimensions at least as large as "
                                            "the automatic grid");
            }
            points *= extent;
        }
        gv0.nx = fft_grid[0];
        gv0.ny = fft_grid[1];
        gv0.nz = fft_grid[2];
        gv0.explicit_fft_grid = true;
    }
}
void setup_pw_problem_impl(const cpu::Frame& frame, std::vector<std::shared_ptr<const NcPotentialData>> species,
                           NcComposition composition, double ecut_ry, KPointGrid grid, PWSetup& out, PWWorkspace& ws,
                           const PWStrainReference* reference, std::array<int, 3> fft_grid = {}, double ecutrho_ry = 0)
{
    if (!std::isfinite(ecut_ry) || ecut_ry <= 0)
        throw std::invalid_argument("PW setup requires a positive cutoff");
    int n_atoms = frame.nlocal();
    const cpu::Box& box_ang = frame.box;
    cpu::Box box_bohr;
    box_bohr.set_cell(box_ang.cell() * static_cast<AccReal>(units::kAngstromInBohr));

    AccReal ecut_ht = static_cast<AccReal>(ecut_ry) * static_cast<AccReal>(0.5);
    AccReal vol_bohr = box_bohr.volume();
    if (!std::isfinite(vol_bohr) || vol_bohr <= 0)
        throw std::invalid_argument("PW setup requires a finite positive cell volume");
    out.ions.vol_bohr = vol_bohr;
    out.ions.species = std::move(species);
    out.ions.atom_species = std::move(composition.atom_species);
    out.ions.ionic_charges = std::move(composition.ionic_charges);

    out.ions.positions = pos_to_bohr(frame);
    const auto& pos_bohr = out.ions.positions;

    const bool rank0 = log_rank0();

    const int n_elec = composition.n_elec;
    out.ions.n_elec = n_elec;
    out.n_bands = std::max(n_elec / 2, 1);

    if (rank0)
    {
        ATV_INFO("[pw] ========== PW SCF ==========");
        ATV_INFO("[pw] atoms={} elec={} bands={} ecut_ry={} species={}", n_atoms, n_elec, out.n_bands, ecut_ry,
                 out.ions.species.size());
    }

    // === Ewald ===
    std::vector<Vec3> pos_ang;
    const StorageReal* __restrict sp_x = frame.span(kAtom_x);
    const StorageReal* __restrict sp_y = frame.span(kAtom_y);
    const StorageReal* __restrict sp_z = frame.span(kAtom_z);
    pos_ang.reserve(n_atoms);
    for (int i = 0; i < n_atoms; ++i)
    {
        pos_ang.emplace_back(static_cast<AccReal>(sp_x[i]), static_cast<AccReal>(sp_y[i]),
                             static_cast<AccReal>(sp_z[i]));
    }
    // Ewald uses the same charges as V_loc: pseudopotential valence.
    internal::EwaldSummation ewald(pos_ang, out.ions.ionic_charges, box_ang);
    const AccReal ew_total = ewald.total_energy();
    out.ions.ew_total = ew_total;

    if (rank0)
    {
        ATV_DEBUG("[pw] --- Ewald (Ha) ---");
        ATV_DEBUG("[pw]   real={} recip={} self={} background={}", ewald.real_energy(), ewald.recip_energy(),
                  ewald.self_energy(), ewald.background_energy());
        ATV_DEBUG("[pw]   total={} Ha ({} Ry)", ew_total, ew_total * 2.0);
    }

    // === G-vectors ===
    // gv0 is the DENSITY sphere: ρ = |ψ|² has spectral content out to
    // 2·G_max(wfc), i.e. ecutrho = 4·ecut (default). All density-side
    // quantities (ρ, V_H, V_xc, V_loc, V_eff, mixing, energy sums) live
    // on this sphere; the per-k wavefunction spheres stay at ecut.
    // Reserve index space for the largest automatic XC quadrature (3x per axis)
    // before enumerating modes. Even grids have at most as many packed
    // complex points as real points.
    constexpr int max_points = std::numeric_limits<int>::max();
    static_assert(std::numeric_limits<std::size_t>::max() / sizeof(std::complex<AccReal>) >= max_points);
    out.gv0 = reference
                  ? strained_g_vectors(reference->density_modes, box_bohr, Vec3::zeros())
                  : internal::enumerate_g_vectors(box_bohr, static_cast<AccReal>(0.5) * ecutrho_ry, Vec3::zeros(),
                                                  fft_grid == std::array<int, 3>{} ? max_points / 27 : max_points);
    auto& gv0 = out.gv0;
    set_density_grid(gv0, fft_grid, out.ions.species.front()->paw != nullptr);
    if (rank0)
    {
        ATV_DEBUG("[pw] --- G-vectors ---");
        ATV_DEBUG("[pw]   N_G={} G_min={} G_max={}", gv0.count(),
                  gv0.count() > 1 ? std::sqrt(gv0.g[1].norm_squared()) : 0,
                  std::sqrt(gv0.g[gv0.count() - 1].norm_squared()));
        ATV_DEBUG("[pw]   FFT dims(hkl): {}x{}x{}", gv0.nx, gv0.ny, gv0.nz);
    }

    // === Workspace ===
    // Orbital guesses are local to this SCF solve. A new frame/cell or a
    // retry starts from a fresh physical setup, never a failed prior solve.
    ws.wfc = xt::xarray<std::complex<AccReal>>{};
    ws.bind({gv0});
    auto ng = static_cast<std::size_t>(ws.n_g);
    ws.rho_G.resize({ng});
    ws.rho_G_old.resize({ng});
    ws.V_H_G.resize({ng});
    ws.V_xc_G.resize({ng});
    ws.V_eff_G.resize({ng});
    out.V_loc_G.assign(ng, {});
    ws.V_loc_G = out.V_loc_G;
    out.ions.core.prepare(gv0, out.ions.species, vol_bohr);
    ws.mix_beta = static_cast<AccReal>(0.7); // default mixing factor
    ws.omega = vol_bohr;                     // cell volume for real-space integration
    ws.atom_pos_bohr = pos_bohr;             // atom positions for local/nonlocal structure factors

    // Assemble local potential and starting density with the same phases.
    for (int ig = 0; ig < ws.n_g; ++ig)
    {
        ws.rho_G[ig] = {};
    }
    for (std::size_t kind = 0; kind < out.ions.species.size(); ++kind)
    {
        std::vector<Vec3> positions;
        for (std::size_t ia = 0; ia < out.ions.atom_species.size(); ++ia)
        {
            if (out.ions.atom_species[ia] == kind)
                positions.push_back(pos_bohr[ia]);
        }
        if (positions.empty())
            continue;
        const auto& nc = *out.ions.species[kind];
        // Consume each form factor with its phase, without a second G-sized array.
        LocalFourierTable local(nc, vol_bohr, false);
        // Providers without an atomic pseudocharge seed a uniform share.
        if (nc.rho_atom.empty())
            ws.rho_G[0] += static_cast<AccReal>(positions.size()) * nc.z_val / vol_bohr;
        std::vector<AccReal> integrand(nc.rho_atom.size());
        RadialTable density([&](AccReal radius) {
            // PP_RHOATOM stores 4πr²ρ(r), integrated against j₀(Gr).
            for (std::size_t ir = 0; ir < integrand.size(); ++ir)
            {
                const AccReal gr = radius * nc.r[ir];
                const AccReal j0 = gr < static_cast<AccReal>(1e-8)
                                       ? static_cast<AccReal>(1) - gr * gr / static_cast<AccReal>(6)
                                       : std::sin(gr) / gr;
                integrand[ir] = nc.rho_atom[ir] * j0;
            }
            return nc.integrate_radial(integrand) / vol_bohr;
        });
        for (int ig = 0; ig < ws.n_g; ++ig)
        {
            const auto phase = structure_factor(gv0.g[ig], positions);
            const AccReal g = gv0.g[ig].norm();
            out.V_loc_G[ig] += local(g).value * phase;
            out.ions.core.add(kind, ig, phase);
            if (integrand.empty())
                continue;
            ws.rho_G[ig] += density(g) * phase;
        }
    }
    const AccReal total_charge = ws.rho_G[0].real() * vol_bohr;
    if (std::abs(total_charge) > static_cast<AccReal>(1e-16))
    {
        const AccReal rescale = static_cast<AccReal>(n_elec) / total_charge;
        for (int ig = 0; ig < ws.n_g; ++ig)
            ws.rho_G[ig] *= rescale;
    }
    else
    {
        ws.rho_G[0] = static_cast<AccReal>(n_elec) / vol_bohr;
    }

    ws.core_G = out.ions.core.density();
    if (rank0)
        ATV_DEBUG("[pw]   V_loc(G=0)={}", ws.V_loc_G[0].real());

    // gv0 is the density sphere (at least 4*ecut) and its dimensions already cover
    // every density Fourier index. They also avoid aliasing G-G' between
    // retained wavefunctions; a second doubling only oversamples the XC grid.
    ws.fft_nx = gv0.nx;
    ws.fft_ny = gv0.ny;
    ws.fft_nz = gv0.nz;
    ws.nr = ws.fft_nx * ws.fft_ny * ws.fft_nz;
    ws.nc = (ws.fft_nx / 2 + 1) * ws.fft_ny * ws.fft_nz;
    ws.rho_r.resize({static_cast<std::size_t>(ws.nr)});
    ws.V_xc_r.resize({static_cast<std::size_t>(ws.nr)});
    ws.fft = std::make_unique<internal::FFTPlan3D>(ws.fft_nx, ws.fft_ny, ws.fft_nz);

    if (rank0)
        ATV_DEBUG("[pw]   Density FFT grid: {}x{}x{} (nr={})", ws.fft_nx, ws.fft_ny, ws.fft_nz, ws.nr);

    out.mesh = assemble_k_mesh(out.ions, box_bohr, ecut_ht, std::move(grid),
                               reference ? reference->wavefunction_modes : std::span<const GVectorList>{});
}
} // namespace

std::array<int, 3> compact_band_grid(const GVectorList& density, std::span<const GVectorList> spheres,
                                     std::array<int, 3> full)
{
    using Axis = std::vector<int> GVectorList::*;
    const std::array<Axis, 3> axes{&GVectorList::h, &GVectorList::k, &GVectorList::l};
    std::array<int, 3> grid{};
    for (int a = 0; a < 3; ++a)
    {
        int extent = 0;
        for (int x : density.*axes[a])
            extent = std::max(extent, std::abs(x));
        for (const auto& sphere : spheres)
        {
            const auto& indices = sphere.*axes[a];
            if (indices.empty())
                continue;
            const auto [lo, hi] = std::ranges::minmax_element(indices);
            extent = std::max(extent, *hi - *lo);
        }
        grid[a] = full[a];
        for (int n = 2 * (extent + 1); n < full[a]; n += 2)
        {
            int rest = n;
            for (int factor : {2, 3, 5})
            {
                while (rest % factor == 0)
                    rest /= factor;
            }
            if (rest == 1)
            {
                grid[a] = n;
                break;
            }
        }
    }
    return grid;
}

PWWorkspace& prepare_band_workspace(PWWorkspace& full, PWWorkspace& compact, std::span<const GVectorList> spheres,
                                    bool truncate)
{
    const std::array<int, 3> original{full.fft_nx, full.fft_ny, full.fft_nz};
    // <G|V|G'> samples only V(G-G'). Every smooth density product
    // has this same support. When augmentation extends much farther,
    // transform only the difference box here, keeping the full V and
    // rho spheres for the augmentation, Poisson and XC contractions.
    const GVectorList empty;
    const auto grid = compact_band_grid(truncate ? empty : *full.gvec, spheres, original);
    if (grid == original)
        return full;
    compact.fft_nx = grid[0];
    compact.fft_ny = grid[1];
    compact.fft_nz = grid[2];
    compact.fft = std::make_unique<FFTPlan3D>(grid[0], grid[1], grid[2]);
    compact.nr = compact.fft->nr();
    compact.nc = compact.fft->nc();
    compact.omega = full.omega;
    compact.nspin = full.nspin;
    compact.atom_pos_bohr = full.atom_pos_bohr;
    compact.bind(full.point());
    return compact;
}

bool is_gamma_only(const PWKMesh& mesh) { return mesh.gv_k.size() == 1 && mesh.gv_k.front().kvec.norm_squared() == 0; }

std::array<int, 3> translation_periods(const Frame& frame, std::span<const std::size_t> species,
                                       std::vector<int>& representatives)
{
    representatives.clear();
    const int atoms = frame.nlocal();
    if (atoms < 2 || species.size() != static_cast<std::size_t>(atoms))
        return {1, 1, 1};

    // Any repetition count divides the atom count. Use an integer torus
    // divisible by all candidates so translations have no rounding drift.
    // The bins affect only the initial guess, never the actual geometry.
    const long long period = 1000000000LL * atoms;
    using Site = std::pair<std::array<long long, 3>, std::size_t>;
    std::map<Site, int> rows;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    for (int i = 0; i < atoms; ++i)
    {
        const auto frac = frame.box.to_fractional({x[i], y[i], z[i]});
        Site site{{}, species[i]};
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(frac[d]))
                return {1, 1, 1};
            site.first[d] = std::llround((frac[d] - std::floor(frac[d])) * static_cast<double>(period)) % period;
        }
        if (!rows.emplace(site, i).second)
            return {1, 1, 1};
    }
    std::array<int, 3> repeats{1, 1, 1};
    int remaining = atoms;
    for (int d = 0; d < 3; ++d)
    {
        for (int n = remaining; n > 1; --n)
        {
            if (remaining % n)
                continue;
            const bool periodic = std::ranges::all_of(rows, [&](const auto& entry) {
                auto shifted = entry.first;
                shifted.first[d] = (shifted.first[d] + period / n) % period;
                return rows.contains(shifted);
            });
            if (periodic)
            {
                repeats[d] = n;
                remaining /= n;
                break;
            }
        }
    }
    if (remaining < atoms)
    {
        for (const auto& [site, row] : rows)
        {
            const auto& p = site.first;
            if (p[0] < period / repeats[0] && p[1] < period / repeats[1] && p[2] < period / repeats[2])
                representatives.push_back(row);
        }
    }
    return repeats;
}

void seed_strained_spin_density(const PWSetup& reference, PWDensityView density, const PWSetup& strained,
                                PWWorkspace& ws)
{
    // Kinetic sorting can permute modes under infinitesimal shear. Match
    // Miller indices and start any newly admitted mode at zero.
    const auto& from = reference.gv0;
    const auto& to = strained.gv0;
    std::map<std::array<int, 3>, int> index;
    for (int i = 0; i < from.count(); ++i)
        index.emplace(std::array{from.h[i], from.k[i], from.l[i]}, i);
    const AccReal scale = reference.ions.vol_bohr / strained.ions.vol_bohr;
    for (int i = 0; i < to.count(); ++i)
    {
        const auto it = index.find({to.h[i], to.k[i], to.l[i]});
        for (int s = 0; s < 2; ++s)
            ws.rho_spin_G[s][i] = it == index.end() ? std::complex<AccReal>{} : density.spin[s][it->second] * scale;
        ws.rho_G[i] = ws.rho_spin_G[0][i] + ws.rho_spin_G[1][i];
    }
}

// Widths of the initial atomic densities by period and valence. Last entry of
// each row gives the prescribed width for larger valences. Widths are in Bohr.
void seed_gth_spin_density(const PWSetup& setup, NcProviders potentials, PWWorkspace& ws)
{
    const auto width = [](int z, int valence) {
        const int core = z - valence;
        const auto select = [valence](std::initializer_list<double> row) {
            return row.begin()[std::min(static_cast<std::size_t>(valence), row.size()) - 1];
        };
        if (core < 1)
            return select({.6, .4, .3, .25, .2});
        if (core <= 2)
            return select({1.8, 1.4, 1., .7, .6, .5, .4, .35, .3});
        if (core <= 10)
            return select({2., 1.6, 1.25, 1.1, 1., .9, .8, .7, .7, .7, .6});
        if (core <= 12)
            return select({1.9, 1.5, 1.15, 1., .9, .8, .7, .6, .6, .6, .5});
        if (core <= 18)
            return select({2., 1.8, 1.5, 1.2, 1., .9, .85, .8, .75, .7, .65, .65, .6});
        if (core <= 28)
            return select({1.5, 1.25, 1.15, 1.05, 1., .95, .95, .9, .9, .85, .85, .8, .8, .75, .7});
        if (core <= 36)
            return select({2., 2., 1.6, 1.4, 1.25, 1.1, 1., .95, .9, .85, .8, .75, .7});
        return select({2., 2., 1.55, 1.25, 1.15, 1.1, 1.05, 1., .95, .9, .85, .85, .8});
    };
    const auto& ions = setup.ions;
    for (std::size_t k = 0; k < potentials.size(); ++k)
    {
        const auto* gth = dynamic_cast<const GthPseudopotential*>(potentials[k].get());
        if (!gth || gth->valence() <= 0)
            continue;
        std::vector<Vec3> positions;
        for (std::size_t i = 0; i < ions.atom_species.size(); ++i)
        {
            if (ions.atom_species[i] == k)
                positions.push_back(ions.positions[i]);
        }
        if (positions.empty())
            continue;
        const double length = width(gth->atomic_number(), gth->valence());
        // G=0 is already normalized. Transform the Gaussian analytically.
        for (int i = 1; i < ws.n_g; ++i)
        {
            ws.rho_G[i] += structure_factor(setup.gv0.g[i], positions) *
                           (gth->valence() / ions.vol_bohr * std::exp(-length * length * setup.gv0.ekin[i]));
        }
    }
}

double resolve_ecutrho_ry(double ecut, std::optional<double> rho)
{
    const double ecutrho_ry = rho.value_or(4 * ecut);
    if (!(ecut > 0) || !std::isfinite(ecutrho_ry) || ecutrho_ry < 4 * ecut)
    {
        throw std::invalid_argument("PW requires positive ecut_ry and finite "
                                    "ecutrho_ry >= 4 * ecut_ry");
    }
    return ecutrho_ry;
}

void setup_pw_problem(const cpu::Frame& frame, NcProviders potentials, double ecut_ry,
                      const ATV::electronic::MonkhorstPack& k_points, PWSetup& out, PWWorkspace& workspace,
                      std::array<int, 3> fft_grid, std::optional<double> ecutrho_ry,
                      std::vector<std::shared_ptr<const NcPotentialData>> species)
{
    const double density_cutoff = resolve_ecutrho_ry(ecut_ry, ecutrho_ry);
    auto composition = species.empty() ? assign_nc_species(frame, potentials) : assign_nc_species(frame, species);
    species.reserve(potentials.size());
    for (const auto& potential : potentials)
        species.push_back(std::make_shared<const NcPotentialData>(*potential));
    KPointGrid grid;
    for (const auto& k : cpu::electronic::sample_kpoints(k_points))
    {
        grid.kpoints.emplace_back(k.frac[0], k.frac[1], k.frac[2]);
        grid.weights.push_back(static_cast<AccReal>(k.weight));
    }
    setup_pw_problem_impl(frame, std::move(species), std::move(composition), ecut_ry, std::move(grid), out, workspace,
                          nullptr, fft_grid, density_cutoff);
}

void setup_pw_problem_fixed_basis(const cpu::Frame& frame, PWStrainReference reference, double ecut_ry, PWSetup& out,
                                  PWWorkspace& workspace)
{
    if (&reference.density_modes == &out.gv0 || reference.density_modes.count() == 0 ||
        reference.wavefunction_modes.size() != reference.grid.kpoints.size() || reference.grid.kpoints.empty())
        throw std::invalid_argument("PW fixed-basis setup requires a distinct complete reference");
    auto composition = assign_nc_species(frame, reference.ions.species);
    setup_pw_problem_impl(frame, reference.ions.species, std::move(composition), ecut_ry, reference.grid, out,
                          workspace, &reference);
    const auto same_modes = [](const GVectorList& a, const GVectorList& b) {
        return a.h == b.h && a.k == b.k && a.l == b.l && a.nx == b.nx && a.ny == b.ny && a.nz == b.nz &&
               a.count() == b.count();
    };
    if (!same_modes(out.gv0, reference.density_modes) || out.mesh.gv_k.size() != reference.wavefunction_modes.size())
        throw std::logic_error("PW fixed-basis density modes changed");
    for (std::size_t ik = 0; ik < out.mesh.gv_k.size(); ++ik)
    {
        if (!same_modes(out.mesh.gv_k[ik], reference.wavefunction_modes[ik]))
            throw std::logic_error("PW fixed-basis wavefunction modes changed");
    }
}

PWKMesh make_pw_k_mesh(const PWIons& ions, const cpu::Box& box, double ecut_ry, const std::vector<Vec3>& kfrac)
{
    if (kfrac.empty())
        throw std::invalid_argument("PW k-mesh: empty k-list");
    cpu::Box box_bohr;
    box_bohr.set_cell(box.cell() * static_cast<AccReal>(units::kAngstromInBohr));
    KPointGrid grid;
    grid.kpoints = kfrac;
    grid.weights.assign(kfrac.size(), static_cast<AccReal>(1) / static_cast<AccReal>(kfrac.size()));
    return assemble_k_mesh(ions, box_bohr, static_cast<AccReal>(ecut_ry) * static_cast<AccReal>(.5), std::move(grid),
                           {});
}

void solve_pulay_coefficients(const AccReal* B, int m, AccReal* c_out)
{
    // Same unit-sum system as cpu::linalg::pulay_coefficients. The previous
    // bordered matrix used +1 on the constraint row; that only flips the
    // Lagrange multiplier. A rejected solve leaves nonfinite coefficients so
    // pulay_mix drops the oldest history entry.
    if (m < 1)
        return;
    std::vector<double> gram(static_cast<std::size_t>(m) * static_cast<std::size_t>(m));
    std::vector<double> solved(static_cast<std::size_t>(m), 0.0);
    for (std::size_t i = 0; i < gram.size(); ++i)
        gram[i] = static_cast<double>(B[i]);
    if (!cpu::linalg::try_pulay_coefficients(gram.data(), m, solved.data()))
    {
        for (int i = 0; i < m; ++i)
            c_out[i] = std::numeric_limits<AccReal>::quiet_NaN();
        return;
    }
    for (int i = 0; i < m; ++i)
        c_out[i] = static_cast<AccReal>(solved[static_cast<std::size_t>(i)]);
}

void pulay_mix(xt::xarray<std::complex<AccReal>>& output, const xt::xarray<std::complex<AccReal>>& input,
               std::vector<xt::xarray<std::complex<AccReal>>>& residual_history,
               std::vector<xt::xarray<std::complex<AccReal>>>& density_history, AccReal fraction, int history_depth)
{
    const auto n = input.size();
    if (n == 0 || output.size() != n || history_depth < 0 || residual_history.size() != density_history.size() ||
        !std::isfinite(fraction))
        throw std::invalid_argument("PW Pulay mix: invalid shape or controls");
    const auto finite_vector = [n](const auto& values) {
        if (values.size() != n)
            return false;
        return std::all_of(values.begin(), values.end(),
                           [](const auto& z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); });
    };
    if (!finite_vector(input) || !finite_vector(output))
        throw std::invalid_argument("PW Pulay mix: nonfinite density");
    for (std::size_t i = 0; i < residual_history.size(); ++i)
    {
        if (!finite_vector(residual_history[i]) || !finite_vector(density_history[i]))
            throw std::invalid_argument("PW Pulay mix: invalid history");
    }

    xt::xarray<std::complex<AccReal>> residual = output - input;
    if (!finite_vector(residual))
        throw std::invalid_argument("PW Pulay mix: nonfinite residual");
    if (history_depth == 0)
    {
        output = input + fraction * residual;
        residual_history.clear();
        density_history.clear();
        return;
    }
    residual_history.push_back(residual);
    density_history.push_back(input);
    while (static_cast<int>(residual_history.size()) > history_depth)
    {
        residual_history.erase(residual_history.begin());
        density_history.erase(density_history.begin());
    }

    for (;;)
    {
        const int depth = static_cast<int>(residual_history.size());
        if (depth == 1)
        {
            output = input + fraction * residual;
            return;
        }
        std::vector<AccReal> B(static_cast<std::size_t>(depth) * depth, static_cast<AccReal>(0));
        AccReal scale = 0;
        for (int i = 0; i < depth; ++i)
        {
            for (int j = i; j < depth; ++j)
            {
                AccReal dot = 0;
                for (std::size_t g = 0; g < n; ++g)
                    dot += std::real(std::conj(residual_history[i][g]) * residual_history[j][g]);
                B[i * depth + j] = B[j * depth + i] = dot;
            }
            scale = std::max(scale, B[i * depth + i]);
        }
        // A common Gram scale leaves the constrained minimum unchanged and
        // prevents the shared solver's absolute pivot guard from discarding
        // physically small density residuals near self-consistency.
        if (scale > static_cast<AccReal>(0) && std::isfinite(scale))
        {
            for (auto& value : B)
                value /= scale;
        }
        std::vector<AccReal> coefficients(depth, static_cast<AccReal>(0));
        solve_pulay_coefficients(B.data(), depth, coefficients.data());
        AccReal sum = 0;
        bool valid = std::isfinite(scale);
        for (const auto value : coefficients)
        {
            valid = valid && std::isfinite(value);
            sum += value;
        }
        valid = valid && std::isfinite(sum) && std::abs(sum - static_cast<AccReal>(1)) < static_cast<AccReal>(1e-10);
        if (valid)
        {
            xt::xarray<std::complex<AccReal>> mixed = xt::zeros<std::complex<AccReal>>({n});
            for (int i = 0; i < depth; ++i)
            {
                for (std::size_t g = 0; g < n; ++g)
                    mixed[g] += (coefficients[i] / sum) * (density_history[i][g] + fraction * residual_history[i][g]);
            }
            if (finite_vector(mixed))
            {
                output = std::move(mixed);
                return;
            }
        }
        // An unusable singular history is reduced to its newest independent
        // information; the one-entry endpoint is ordinary linear mixing.
        residual_history.erase(residual_history.begin());
        density_history.erase(density_history.begin());
    }
}

PWEnergyTerms combine_energy_terms(AccReal e_band, AccReal e_h, AccReal e_xc_int, AccReal e_loc, AccReal e_xc,
                                   AccReal ew_total)
{
    PWEnergyTerms t;
    t.e_h = e_h;
    t.e_xc_int = e_xc_int;
    t.e_loc = e_loc;
    // one-electron = Σ ε_i - ∫ρ V_H - ∫ρ V_xc
    t.e_one = e_band - static_cast<AccReal>(2.0) * t.e_h - t.e_xc_int;
    // total = one-electron + Hartree + XC + Ewald
    t.total = t.e_one + t.e_h + e_xc + ew_total;
    return t;
}

PWEnergyTerms iteration_energy(const PWWorkspace& ws, AccReal e_band, AccReal ew_total, AccReal vol_bohr)
{
    // Energy decomposition
    // Parseval: ∫ρ(r)v(r)d³r = Ω·Σ_G Re[ρ*(G)·v(G)] — both real AND
    // imaginary parts contribute (ρ_G is complex for any cell without
    // inversion symmetry about the origin; taking Re·Re only silently
    // dropped the Im·Im half and tilted E(V)).
    AccReal e_h = 0;
    AccReal e_xc_int = 0;
    AccReal e_loc = 0;
    for (int i = 0; i < ws.n_g; ++i)
    {
        std::complex<AccReal> rh = ws.rho_G[i];
        e_h += static_cast<AccReal>(0.5) * std::real(std::conj(rh) * ws.V_H_G[i]);
        if (ws.nspin == 1)
            e_xc_int += std::real(std::conj(rh) * ws.V_xc_G[i]);
        e_loc += std::real(std::conj(rh) * ws.V_loc_G[i]);
    }
    e_loc *= vol_bohr;
    e_h *= vol_bohr;
    // XCBuilder already integrates rho_up*v_up + rho_down*v_down,
    // including the volume; the scratch V_xc_G holds only the last spin.
    e_xc_int = ws.nspin == 2 ? ws.e_xc_int_spin : e_xc_int * vol_bohr;

    return combine_energy_terms(e_band, e_h, e_xc_int, e_loc, ws.E_xc, ew_total);
}

void log_iteration_energy(const PWEnergyTerms& terms, const PWWorkspace& ws, AccReal ew_total, int iter)
{
    if (!log_rank0())
        return;
    ATV_DEBUG("[pw] iter={} one_e={:.6f} hartree={:.6f} xc={:.6f} "
              "ewald={:.6f} total_ha={:.8f} ({:.8f} Ry)",
              iter + 1, terms.e_one, terms.e_h, ws.E_xc, ew_total, terms.total,
              terms.total / rounded_units::rydberg_to_hartree);
}

} // namespace ATV::cpu::pw::internal
