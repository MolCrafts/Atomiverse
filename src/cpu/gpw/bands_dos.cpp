#include "atomiverse/cpu/units/frame.h"
/// @file cpu/gpw/bands_dos.cpp
/// @brief Band-structure and multi-k DOS post-processing on GPW.

#include "atomiverse/cpu/gpw/bands_dos.h"

#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace cpu {
namespace gpw {

using internal::GpwAtom;

namespace {

using internal::CplxMatrix;
using internal::KPoint;
using Cplx = std::complex<double>;

// Bands always borrows the mesh. Dos commits its replacement on success.
struct MeshOverride {
    GpwDft& method;
    int mesh[3];
    std::vector<std::array<double, 3>> points;
    std::vector<double> weights;
    bool commit = false;

    explicit MeshOverride(GpwDft& m)
        : method(m), mesh{m.k_mesh[0], m.k_mesh[1], m.k_mesh[2]} {
        points.swap(m.k_points);
        weights.swap(m.k_point_weights);
    }
    ~MeshOverride() {
        if (!commit) {
            std::copy_n(mesh, 3, method.k_mesh);
            points.swap(method.k_points);
            weights.swap(method.k_point_weights);
        }
    }
    MeshOverride(const MeshOverride&) = delete;
    MeshOverride& operator=(const MeshOverride&) = delete;
};

constexpr double kBuildScreen = 1e-12;

std::vector<KPoint>
kpoints_from_frac(const std::vector<std::array<double, 3>>& kfrac,
                  const std::vector<double>& weights) {
    std::vector<KPoint> kpts;
    kpts.reserve(kfrac.size());
    for (std::size_t i = 0; i < kfrac.size(); ++i) {
        KPoint kp;
        kp.frac[0] = kfrac[i][0];
        kp.frac[1] = kfrac[i][1];
        kp.frac[2] = kfrac[i][2];
        kp.weight = weights.empty() ? 1.0 / static_cast<double>(kfrac.size())
                                    : weights[i];
        kpts.push_back(kp);
    }
    return kpts;
}

void reject_unsupported(const GpwDft& m) {
    if (m.nonperiodic)
        throw std::invalid_argument(
            "gpw::Bands: nonperiodic (MT) cells are not supported "
            "(need a periodic orthorhombic cell)");
    if (m.ngrids > 1)
        throw std::invalid_argument(
            "gpw::Bands: multigrid NSCF is not product yet "
            "(set ngrids=1)");
    if (!m.plus_u.empty())
        throw std::invalid_argument(
            "gpw::Bands: DFT+U on the band path is not product yet "
            "(clear plus_u)");
    if (m.d3 || m.d3bj || m.d4 || m.ts || m.xdm || m.mbd || m.vdw_df
        || m.vdw_df2 || m.rvv10)
        throw std::invalid_argument(
            "gpw::Bands: dispersion on the band path is not product yet "
            "(clear d3/d3bj/d4/ts/xdm/mbd/vdw_df/vdw_df2/rvv10)");
}

/// Write the edges [Ha]. A spectrum without empty states has no gap.
void publish(const electronic::BandEdges& edges, auto& out) {
    out.e_vbm_ha = edges.valence.energy;
    out.e_cbm_ha =
        edges.conduction.k < 0 ? edges.valence.energy : edges.conduction.energy;
    out.gap_ha = out.e_cbm_ha - out.e_vbm_ha;
}

} // namespace

void Bands::set_diamond_path(int n_seg) {
    kfrac = electronic::fcc_band_path(n_seg);
}

BandsResult Bands::compute(GpwDft& method, Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return compute(method, native);
        });
    if (n_bands < 2)
        throw std::invalid_argument(
            "gpw::Bands::compute: n_bands must be >= 2");
    const bool uks = method.is_uks();
    const bool use_smear = (method.smearing != ATV::electronic::Smearing::none);
    if (!uks) {
        if (method.n_occ < 1)
            throw std::invalid_argument(
                "gpw::Bands::compute: method.n_occ must be >= 1 "
                "(closed-shell RKS)");
        if (n_bands < method.n_occ)
            throw std::invalid_argument(
                "gpw::Bands::compute: n_bands must be >= n_occ so the gap is "
                "defined");
    } else {
        if (method.n_alpha < 1 || method.n_beta < 1)
            throw std::invalid_argument(
                "gpw::Bands::compute: UKS requires n_alpha, n_beta >= 1");
        const int n_need = std::max(method.n_alpha, method.n_beta);
        if (n_bands < n_need)
            throw std::invalid_argument(
                "gpw::Bands::compute: n_bands must cover max(n_alpha, n_beta)");
    }
    reject_unsupported(method);

    for (std::size_t i = 0; i < kfrac.size(); ++i)
        for (double coordinate : kfrac[i])
            if (!std::isfinite(coordinate))
                throw std::invalid_argument("gpw::Bands::compute: kfrac["
                                            + std::to_string(i)
                                            + "] must have finite coordinates");

    Bands defaults;
    if (kfrac.empty())
        defaults.set_diamond_path();
    const auto& path = kfrac.empty() ? defaults.kfrac : kfrac;

    // ── 1. Multi-k SCF density ──────────────────────────────────────────
    // Pure Γ (k_mesh={1,1,1} and empty k_points) has no P_k payload — force
    // the k path via an explicit Γ point so the density lives on P_k.
    const bool pure_gamma = method.k_points.empty() && method.k_mesh[0] == 1
                            && method.k_mesh[1] == 1 && method.k_mesh[2] == 1;
    std::optional<MeshOverride> override_mesh;
    if (pure_gamma) {
        override_mesh.emplace(method);
        method.k_points = {{0.0, 0.0, 0.0}};
        method.k_point_weights = {1.0};
    }
    const GpwResult& scf = method.calc_energy(frame);
    override_mesh.reset();

    if (scf.P_k.empty() || scf.k_frac.empty()
        || static_cast<int>(scf.P_k.size()) != scf.n_kpts)
        throw std::runtime_error(
            "gpw::Bands::compute: SCF did not populate multi-k P_k "
            "(need k_mesh / k_points on the method for the density)");
    if (uks
        && (scf.P_k_beta.empty()
            || static_cast<int>(scf.P_k_beta.size()) != scf.n_kpts))
        throw std::runtime_error(
            "gpw::Bands::compute: UKS SCF did not populate multi-k P_k_beta");

    // Freeze the same KS potential used for the accepted mesh orbitals.
    const auto& geometry = internal::GpwDftAccess::geometry(method);
    const auto& ws = internal::GpwDftAccess::workspace(method);
    const auto& atoms = geometry.atoms;
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const auto* mimg = geometry.ao.mimg;
    const int nb = geometry.ao.nb();
    const auto& grid = geometry.grid;
    const auto& veff = ws.veff;
    const auto& veff_a = ws.veff_a;
    const auto& veff_b = ws.veff_b;

    // ── 3. NSCF diagonalization on the path ─────────────────────────────
    std::vector<double> path_w(path.size(),
                               1.0 / static_cast<double>(path.size()));
    std::vector<KPoint> path_kpts = kpoints_from_frac(path, path_w);
    const int nk = static_cast<int>(path_kpts.size());

    std::vector<CplxMatrix> S_k, T_k;
    internal::build_overlap_kinetic_k(
        basis, radii, method.cell_bohr().data(), mimg, kBuildScreen, path_kpts,
        S_k, T_k, method.local_pp_on_grid ? 0 : method.eps_default);
    std::vector<CplxMatrix> Vnl_k(static_cast<std::size_t>(nk),
                                  CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    internal::add_nonlocal_kb_k(
        Vnl_k, basis, atoms, radii, method.cell_bohr().data(), mimg,
        kBuildScreen, path_kpts,
        method.local_pp_on_grid ? 0 : method.eps_default);

    if (!method.local_pp_on_grid)
        internal::add_local_k(Vnl_k, basis, atoms, method.cell_bohr().data(),
                              path_kpts, method.eps_default);
    const bool products = !geometry.product_grid.levels.empty();
    internal::KpointBasisGrid kbg_path;
    std::vector<std::vector<Cplx>> phases;
    using Blocks = std::vector<std::vector<double>>;
    Blocks alpha, beta;
    if (products) {
        phases = internal::build_bloch_cell_phases(path_kpts,
                                                   geometry.products.cells);
        auto integrate = [&](const auto& potential) {
            return multigrid_integrate_veff_cells(
                geometry.product_grid, geometry.products, nb, potential,
                method.eps_default);
        };
        alpha = integrate(uks ? veff_a : veff);
        if (uks)
            beta = integrate(veff_b);
    } else
        kbg_path = internal::build_kpoint_basis_grid(grid, basis, path_kpts,
                                                     method.eps_default);

    BandsResult out;
    out.kfrac = path;
    out.nspin = uks ? 2 : 1;
    out.scf_converged = scf.converged;
    out.energy_ha = scf.e_total;
    out.e_fermi_ha = use_smear ? scf.e_fermi : 0.0;
    out.eigenvalues_ha.resize(static_cast<std::size_t>(nk));
    if (uks)
        out.eigenvalues_beta_ha.resize(static_cast<std::size_t>(nk));

    const int n_occ_min =
        uks ? std::max(method.n_alpha, method.n_beta) : method.n_occ;

    internal::for_each_k(0, nk, 1, [&](int ik) {
        internal::KOrth orth(S_k[static_cast<std::size_t>(ik)],
                             method.lindep_threshold);
        auto diag_channel = [&](const std::vector<double>& v_eff,
                                const Blocks& blocks,
                                std::vector<double>& row) {
            const CplxMatrix Vg =
                products
                    ? internal::phase_bloch_potential(nb, blocks, phases[ik])
                    : internal::integrate_potential_k(kbg_path, ik, v_eff);
            const CplxMatrix H = T_k[static_cast<std::size_t>(ik)]
                                 + Vnl_k[static_cast<std::size_t>(ik)] + Vg;
            auto [eps, C] = internal::diagonalize_k(H, orth);
            (void)C;
            const int m = static_cast<int>(eps.size());
            const int nrep = std::min(n_bands, m);
            if (nrep < n_occ_min)
                throw std::runtime_error(
                    "gpw::Bands::compute: only " + std::to_string(m)
                    + " independent directions at path k #" + std::to_string(ik)
                    + " but need >= " + std::to_string(n_occ_min));
            row.assign(eps.begin(), eps.begin() + nrep);
        };

        if (uks) {
            diag_channel(veff_a, alpha,
                         out.eigenvalues_ha[static_cast<std::size_t>(ik)]);
            diag_channel(veff_b, beta,
                         out.eigenvalues_beta_ha[static_cast<std::size_t>(ik)]);
        } else {
            diag_channel(veff, alpha,
                         out.eigenvalues_ha[static_cast<std::size_t>(ik)]);
        }
    });

    // Gap character for fixed-occupation paths only (metallic: E_F is the pin).
    if (!use_smear) {
        electronic::BandEdges edges;
        edges.scan(out.eigenvalues_ha, uks ? method.n_alpha : method.n_occ);
        if (uks)
            edges.scan(out.eigenvalues_beta_ha, method.n_beta, 1);
        publish(edges, out);
        out.vbm_k = edges.valence.k;
        out.vbm_band = edges.valence.band;
        out.cbm_k = edges.conduction.k;
        out.cbm_band = edges.conduction.band;
    }
    return out;
}

namespace {

std::vector<std::vector<double>>
cap_bands(const std::vector<std::vector<double>>& evals, int n_bands) {
    if (n_bands <= 0)
        return evals;
    std::vector<std::vector<double>> out(evals.size());
    for (std::size_t ik = 0; ik < evals.size(); ++ik) {
        const int m = static_cast<int>(evals[ik].size());
        const int take = std::min(n_bands, m);
        out[ik].assign(evals[ik].begin(),
                       evals[ik].begin() + static_cast<std::ptrdiff_t>(take));
    }
    return out;
}

void flatten_spectrum(const std::vector<std::vector<double>>& evals,
                      const std::vector<double>& k_weights, int n_bands_use,
                      std::vector<double>& flat_e,
                      std::vector<double>& flat_w) {
    const int nk = static_cast<int>(evals.size());
    flat_e.clear();
    flat_w.clear();
    flat_e.reserve(static_cast<std::size_t>(nk * std::max(n_bands_use, 1)));
    flat_w.reserve(flat_e.capacity());
    for (int ik = 0; ik < nk; ++ik) {
        const double w = k_weights[static_cast<std::size_t>(ik)];
        const int m =
            static_cast<int>(evals[static_cast<std::size_t>(ik)].size());
        const int take = (n_bands_use > 0) ? std::min(n_bands_use, m) : m;
        for (int b = 0; b < take; ++b) {
            flat_e.push_back(evals[static_cast<std::size_t>(ik)]
                                  [static_cast<std::size_t>(b)]);
            flat_w.push_back(w);
        }
    }
}

} // namespace

DosResult Dos::compute(GpwDft& method, Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return compute(method, native);
        });
    internal::GpwDftAccess::set_cell(method,
                                     internal::cell_from_box(frame.box));
    const std::vector<GpwAtom> atoms =
        internal::GpwDftAccess::atoms_from_frame(method, frame);
    if (k_mesh < 1 && !use_method_k_list)
        throw std::invalid_argument("Dos::compute: k_mesh must be >= 1");
    if (!(sigma_ha > 0.0))
        throw std::invalid_argument("Dos::compute: sigma_ha must be > 0");
    if (n_bins < 2)
        throw std::invalid_argument("Dos::compute: n_bins must be >= 2");
    if (n_bands < 0)
        throw std::invalid_argument("Dos::compute: n_bands must be >= 0");

    std::optional<MeshOverride> override_mesh;
    if (!use_method_k_list) {
        override_mesh.emplace(method);
        method.k_mesh[0] = k_mesh;
        method.k_mesh[1] = k_mesh;
        method.k_mesh[2] = k_mesh;
    }

    // Multi-k path requires a non-Γ mesh or an explicit list.
    const bool has_explicit = !method.k_points.empty();
    const bool multi = has_explicit || method.k_mesh[0] != 1
                       || method.k_mesh[1] != 1 || method.k_mesh[2] != 1;
    if (!multi)
        throw std::invalid_argument(
            "Dos::compute: multi-k mesh required (set Dos::k_mesh >= 2, or "
            "pass use_method_k_list with a non-Γ GpwDft::k_mesh / k_points). "
            "Example: dos.k_mesh = 2; dos.compute(method, frame);");

    const GpwResult& scf = method.calc_energy(frame);

    if (scf.eps_k.empty() || scf.k_weights.empty() || scf.n_kpts < 1)
        throw std::runtime_error(
            "Dos::compute: multi-k SCF left empty eps_k / k_weights "
            "(internal multi-k payload missing)");
    if (static_cast<int>(scf.eps_k.size()) != scf.n_kpts
        || static_cast<int>(scf.k_weights.size()) != scf.n_kpts)
        throw std::runtime_error(
            "Dos::compute: eps_k / k_weights length mismatch vs n_kpts");

    DosResult out;
    out.scf_converged = scf.converged;
    out.scf_energy_ha = scf.e_total;
    out.n_kpts = scf.n_kpts;
    out.e_fermi_ha = scf.e_fermi;

    const bool uks = method.is_uks();
    const bool use_smear = (method.smearing != ATV::electronic::Smearing::none);
    out.nspin = uks ? 2 : 1;

    // Cap band count; GPW diagonalizes the full AO spectrum.
    const int m0 = static_cast<int>(scf.eps_k[0].size());
    const int n_use = (n_bands > 0) ? std::min(n_bands, m0) : m0;
    if (n_use < 1)
        throw std::runtime_error("Dos::compute: no bands in eps_k");
    out.n_bands = n_use;

    auto evals = cap_bands(scf.eps_k, n_use);

    if (!uks) {
        // ── Restricted (RKS) ───────────────────────────────────────────
        if (method.n_occ < 1)
            throw std::invalid_argument(
                "Dos::compute: RKS requires method.n_occ >= 1");
        if (n_use < method.n_occ)
            throw std::invalid_argument("Dos::compute: n_bands ("
                                        + std::to_string(n_use) + ") < n_occ ("
                                        + std::to_string(method.n_occ) + ")");

        electronic::BandEdges edges;
        edges.scan(evals, method.n_occ);
        publish(edges, out);

        std::vector<double> flat_e, flat_w;
        flatten_spectrum(evals, scf.k_weights, n_use, flat_e, flat_w);

        double emin = e_min_ha;
        double emax = e_max_ha;
        if (!(emax > emin)) {
            emin = *std::min_element(flat_e.begin(), flat_e.end())
                   - 4.0 * sigma_ha;
            emax = *std::max_element(flat_e.begin(), flat_e.end())
                   + 4.0 * sigma_ha;
        }

        electronic::gaussian_dos(flat_e, flat_w, emin, emax, n_bins, sigma_ha,
                                 out.energy_ha, out.dos,
                                 /*spin_degeneracy=*/2.0);

        const double e_cut = use_smear ? out.e_fermi_ha : out.e_vbm_ha;
        out.n_elec_to_vbm =
            electronic::integrate_dos_to(out.energy_ha, out.dos, e_cut);
        if (override_mesh)
            override_mesh->commit = true;
        return out;
    }

    // ── Collinear UKS multi-k ───────────────────────────────────────────
    if (scf.eps_k_beta.empty()
        || static_cast<int>(scf.eps_k_beta.size()) != scf.n_kpts)
        throw std::runtime_error(
            "Dos::compute: UKS multi-k missing eps_k_beta payload");
    if (method.n_alpha < 1 || method.n_beta < 1)
        throw std::invalid_argument(
            "Dos::compute: UKS requires n_alpha, n_beta >= 1");

    auto evals_b = cap_bands(scf.eps_k_beta, n_use);
    if (n_use < method.n_alpha || n_use < method.n_beta)
        throw std::invalid_argument(
            "Dos::compute: n_bands must cover max(n_alpha, n_beta)");

    electronic::BandEdges edges;
    edges.scan(evals, method.n_alpha);
    edges.scan(evals_b, method.n_beta, 1);
    publish(edges, out);

    std::vector<double> flat_a, flat_b, flat_w, flat_all, flat_w_all;
    flatten_spectrum(evals, scf.k_weights, n_use, flat_a, flat_w);
    flatten_spectrum(evals_b, scf.k_weights, n_use, flat_b, flat_w);
    flat_all.reserve(flat_a.size() + flat_b.size());
    flat_w_all.reserve(flat_a.size() + flat_b.size());
    for (std::size_t i = 0; i < flat_a.size(); ++i) {
        flat_all.push_back(flat_a[i]);
        flat_w_all.push_back(flat_w[i]);
        flat_all.push_back(flat_b[i]);
        flat_w_all.push_back(flat_w[i]);
    }

    double emin = e_min_ha;
    double emax = e_max_ha;
    if (!(emax > emin)) {
        emin = *std::min_element(flat_all.begin(), flat_all.end())
               - 4.0 * sigma_ha;
        emax = *std::max_element(flat_all.begin(), flat_all.end())
               + 4.0 * sigma_ha;
    }

    electronic::gaussian_dos(flat_a, flat_w, emin, emax, n_bins, sigma_ha,
                             out.energy_ha, out.dos_alpha,
                             /*spin_degeneracy=*/1.0);
    std::vector<double> e_beta;
    electronic::gaussian_dos(flat_b, flat_w, emin, emax, n_bins, sigma_ha,
                             e_beta, out.dos_beta, /*spin_degeneracy=*/1.0);
    electronic::gaussian_dos(flat_all, flat_w_all, emin, emax, n_bins, sigma_ha,
                             out.energy_ha, out.dos, /*spin_degeneracy=*/1.0);

    const double e_cut = use_smear ? out.e_fermi_ha : out.e_vbm_ha;
    out.n_elec_to_vbm =
        electronic::integrate_dos_to(out.energy_ha, out.dos, e_cut);
    if (override_mesh)
        override_mesh->commit = true;
    return out;
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
